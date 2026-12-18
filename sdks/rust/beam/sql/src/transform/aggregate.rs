/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

//! Two-stage Arrow aggregation built on DataFusion's [`AggregateExec`].

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_io::{ArrowRecordBatch, ArrowRecordBatchPCollectionExt};
use arrow_schema::{FieldRef, Schema, SchemaRef};
use beam::coders::BeamIterable;
use beam::transforms::{
    Create, DoFn, Flatten, GroupByKey, PTransform, ParDo, ProcessContext, WithKeys,
};
use beam::values::{IsBounded, PCollection};
use beam::windowing::is_globally_windowed;
use beam::{Error, Result};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::aggregate::AggregateFunctionExpr;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
use datafusion::prelude::SessionContext;

use crate::transform::{PartitionFn, beam_iterable_exec, execute_plan, invalid_transform_output};

/// Two-stage hash or global aggregation over [`ArrowRecordBatch`] elements.
///
/// Pre-aggregates input batches into partial aggregates before [`GroupByKey`] to reduce
/// shuffle volume, then merges each partition's partial batches into `output_schema`.
pub(crate) struct Aggregate {
    group_by: Arc<PhysicalGroupBy>,
    aggregates: Arc<[Arc<AggregateFunctionExpr>]>,
    filters: Arc<[Option<Arc<dyn PhysicalExpr>>]>,
    output_schema: SchemaRef,
    num_partitions: usize,
}

impl Aggregate {
    const GLOBAL_PARTITION_ID: i32 = 0;

    /// Creates a two-stage aggregation transform.
    pub(crate) fn new(
        group_by: PhysicalGroupBy,
        aggregates: Vec<Arc<AggregateFunctionExpr>>,
        filters: Vec<Option<Arc<dyn PhysicalExpr>>>,
        output_schema: SchemaRef,
        num_partitions: usize,
    ) -> Self {
        Self {
            group_by: Arc::new(group_by),
            aggregates: aggregates.into(),
            filters: filters.into(),
            output_schema,
            num_partitions,
        }
    }
}

impl PTransform<PCollection<ArrowRecordBatch>> for Aggregate {
    type Output = PCollection<ArrowRecordBatch>;

    fn expand(&self, input: &PCollection<ArrowRecordBatch>) -> Self::Output {
        let Some(input_schema) = input.arrow_schema() else {
            return invalid_transform_output(
                input.pipeline(),
                "Aggregate input needs an Arrow schema",
            );
        };

        let partial = input.apply(
            "PartialAggregate",
            ParDo::new(PartialAggregateFn {
                group_by: Arc::clone(&self.group_by),
                aggregates: Arc::clone(&self.aggregates),
                filters: Arc::clone(&self.filters),
                input_schema: Arc::clone(&input_schema),
                context: SessionContext::new(),
            }),
        );

        let partial_schema = match build_partial_output_schema(
            input_schema.as_ref(),
            &self.group_by,
            &self.aggregates,
        ) {
            Ok(schema) => schema,
            Err(err) => {
                return invalid_transform_output(
                    input.pipeline(),
                    format!("Failed to build partial aggregate schema: {err}"),
                );
            }
        };

        // A global aggregate (non GROUP BY) produces one result row and has no keys to hash.
        // Give every partial batch the fixed key `0` so GroupByKey combines them into one group.
        // A grouped aggregate (GROUP BY) hashes its group keys into `num_partitions` buckets.
        let (partitioned, final_mode) = if self.group_by.is_true_no_grouping() {
            (
                partition_globally(&partial, &partial_schema),
                AggregateMode::Final,
            )
        } else {
            let partitioned = partial.apply(
                "PartitionByGroupKeys",
                ParDo::new(PartitionFn::new(
                    self.num_partitions,
                    self.group_by.output_exprs(),
                )),
            );
            (partitioned, AggregateMode::FinalPartitioned)
        };

        let grouped = partitioned.apply("GroupByPartition", GroupByKey::new());

        let aggregated = grouped.apply(
            "FinalAggregate",
            ParDo::new(FinalAggregateFn {
                mode: final_mode,
                group_by: Arc::new(self.group_by.as_final()),
                aggregates: Arc::clone(&self.aggregates),
                filters: Arc::clone(&self.filters),
                partial_schema,
                input_schema,
                context: SessionContext::new(),
            }),
        );

        aggregated.with_arrow_schema(&self.output_schema)
    }
}

/// Keys all partial batches to partition `0` for an ungrouped global aggregate.
///
/// On a bounded global window, flattens one empty partial batch so `GroupByKey` still fires
/// partition `0` once when the input table is empty and SQL emits its single default row.
fn partition_globally(
    partial: &PCollection<ArrowRecordBatch>,
    partial_schema: &SchemaRef,
) -> PCollection<(i32, ArrowRecordBatch)> {
    // Send all partial batches to one partition so GroupByKey merges them into one row.
    let keyed = partial.apply(
        "KeyGlobalPartition",
        WithKeys::new(|_: &ArrowRecordBatch| Aggregate::GLOBAL_PARTITION_ID),
    );
    if partial.is_bounded() == IsBounded::Bounded && is_globally_windowed(partial) {
        // Seed one empty batch so GroupByKey fires when the input has zero rows.
        let empty_batch = ArrowRecordBatch::new(RecordBatch::new_empty(Arc::clone(partial_schema)));
        let seed = partial.pipeline().apply(
            "EmptyGlobalSeed",
            Create::new(vec![(Aggregate::GLOBAL_PARTITION_ID, empty_batch)]),
        );
        // Merge real batches with the seed so empty inputs still reach FinalAggregate.
        Flatten::pcollections("FlattenGlobalSeed", &[&keyed, &seed])
    } else {
        keyed
    }
}

/// Builds the intermediate Arrow schema emitted by [`AggregateMode::Partial`]: group key columns
/// followed by each aggregate's accumulator state fields.
fn build_partial_output_schema(
    input_schema: &Schema,
    group_by: &PhysicalGroupBy,
    aggregates: &[Arc<AggregateFunctionExpr>],
) -> Result<SchemaRef> {
    let mut fields: Vec<FieldRef> = group_by
        .group_schema(input_schema)
        .map_err(Error::from)?
        .fields()
        .iter()
        .cloned()
        .collect();
    for aggregate in aggregates {
        fields.extend(
            aggregate
                .state_fields()
                .map_err(Error::from)?
                .iter()
                .cloned(),
        );
    }
    Ok(Arc::new(Schema::new_with_metadata(
        fields,
        input_schema.metadata().clone(),
    )))
}

/// Pre-aggregates each input batch into partial aggregates before [`GroupByKey`].
///
/// Runs [`AggregateExec`] in [`AggregateMode::Partial`] so workers shuffle compact partial
/// batches instead of raw rows.
#[derive(Clone)]
struct PartialAggregateFn {
    group_by: Arc<PhysicalGroupBy>,
    aggregates: Arc<[Arc<AggregateFunctionExpr>]>,
    filters: Arc<[Option<Arc<dyn PhysicalExpr>>]>,
    input_schema: SchemaRef,
    context: SessionContext,
}

impl DoFn for PartialAggregateFn {
    type In = ArrowRecordBatch;
    type Out = ArrowRecordBatch;

    fn process_element(
        &mut self,
        batch: Self::In,
        ctx: &mut ProcessContext<'_, Self::Out>,
    ) -> Result {
        if batch.num_rows() == 0 {
            return Ok(());
        }

        let source = beam_iterable_exec(
            Arc::clone(&self.input_schema),
            BeamIterable::from_vec(vec![batch]),
        )?;
        // AggregateExec::try_new requires owned Vecs of the Arc expression handles.
        let plan = AggregateExec::try_new(
            AggregateMode::Partial,
            Arc::clone(&self.group_by),
            self.aggregates.to_vec(),
            self.filters.to_vec(),
            source,
            Arc::clone(&self.input_schema),
        )?;

        ctx.emit_all(execute_plan(&plan, self.context.task_ctx())?)
    }
}

/// Merges one partition's partial batches into final output rows after [`GroupByKey`].
///
/// Runs [`AggregateExec`] in [`AggregateMode::Final`] for global queries or
/// [`AggregateMode::FinalPartitioned`] for grouped queries.
#[derive(Clone)]
struct FinalAggregateFn {
    mode: AggregateMode,
    group_by: Arc<PhysicalGroupBy>,
    aggregates: Arc<[Arc<AggregateFunctionExpr>]>,
    filters: Arc<[Option<Arc<dyn PhysicalExpr>>]>,
    partial_schema: SchemaRef,
    input_schema: SchemaRef,
    context: SessionContext,
}

impl DoFn for FinalAggregateFn {
    type In = (i32, BeamIterable<ArrowRecordBatch>);
    type Out = ArrowRecordBatch;

    fn process_element(
        &mut self,
        (_partition, partial_batches): Self::In,
        ctx: &mut ProcessContext<'_, Self::Out>,
    ) -> Result {
        let partial_source = beam_iterable_exec(Arc::clone(&self.partial_schema), partial_batches)?;
        // AggregateExec::try_new requires owned Vecs of the Arc expression handles.
        let plan = AggregateExec::try_new(
            self.mode,
            Arc::clone(&self.group_by),
            self.aggregates.to_vec(),
            self.filters.to_vec(),
            partial_source,
            Arc::clone(&self.input_schema),
        )?;

        ctx.emit_all(execute_plan(&plan, self.context.task_ctx())?)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow_array::{Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use beam::coders::BeamIterable;
    use datafusion::common::DFSchema;
    use datafusion::execution::context::ExecutionProps;
    use datafusion::functions_aggregate::expr_fn::sum;
    use datafusion::logical_expr::col as logical_col;
    use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
    use datafusion::physical_expr::aggregate::LoweredAggregateBuilder;
    use datafusion::physical_expr::expressions::col;
    use datafusion::prelude::SessionContext;

    use super::*;

    fn sales_batch(
        schema: &SchemaRef,
        countries: Vec<&str>,
        amounts: Vec<i64>,
    ) -> ArrowRecordBatch {
        let batch = RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(StringArray::from(countries)),
                Arc::new(Int64Array::from(amounts)),
            ],
        )
        .expect("sales batch");
        ArrowRecordBatch::new(batch)
    }

    #[test]
    fn final_aggregate_streams_partial_batches_lazily_from_beam_iterable() {
        let input_schema = Arc::new(Schema::new(vec![
            Field::new("country", DataType::Utf8, false),
            Field::new("amount", DataType::Int64, false),
        ]));
        let df_schema = DFSchema::try_from(Arc::clone(&input_schema)).expect("df schema");
        let lowered = LoweredAggregateBuilder::new(
            &sum(logical_col("amount")),
            &df_schema,
            input_schema.as_ref(),
            &ExecutionProps::new(),
            &PhysicalPlanningContext::default(),
        )
        .build()
        .expect("lowered sum");

        let group_by = Arc::new(PhysicalGroupBy::new_single(vec![(
            col("country", input_schema.as_ref()).expect("country col"),
            "country".to_string(),
        )]));

        let ctx = SessionContext::new();
        let raw_batches = [
            sales_batch(&input_schema, vec!["US", "IN"], vec![10, 20]),
            sales_batch(&input_schema, vec!["US", "UK"], vec![30, 40]),
        ];

        let aggregates = vec![Arc::clone(&lowered.aggregate)];
        let partial_schema =
            build_partial_output_schema(input_schema.as_ref(), &group_by, &aggregates)
                .expect("partial schema");
        let final_group_by = Arc::new(group_by.as_final());
        let final_aggregates = aggregates;

        let partial_batches: Vec<ArrowRecordBatch> = raw_batches
            .into_iter()
            .flat_map(|raw| {
                let source = beam_iterable_exec(
                    Arc::clone(&input_schema),
                    BeamIterable::from_vec(vec![raw]),
                )
                .expect("raw source");
                let partial_plan = AggregateExec::try_new(
                    AggregateMode::Partial,
                    Arc::clone(&group_by),
                    vec![Arc::clone(&lowered.aggregate)],
                    vec![lowered.filter.clone()],
                    source,
                    Arc::clone(&input_schema),
                )
                .expect("partial plan");
                execute_plan(&partial_plan, ctx.task_ctx()).expect("partial batches")
            })
            .collect();

        let pulled = Arc::new(AtomicUsize::new(0));
        let pulled_counter = Arc::clone(&pulled);
        let expected_pulls = partial_batches.len();
        let suffix = partial_batches.into_iter().map(move |batch| {
            pulled_counter.fetch_add(1, Ordering::SeqCst);
            Ok(batch)
        });
        let lazy_iterable = BeamIterable::with_suffix(Vec::new(), Box::new(suffix));

        let partial_source =
            beam_iterable_exec(Arc::clone(&partial_schema), lazy_iterable).expect("partial source");
        assert_eq!(
            pulled.load(Ordering::SeqCst),
            0,
            "partial iterable must not be drained before execution"
        );

        let final_plan = AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_group_by,
            final_aggregates,
            vec![lowered.filter],
            partial_source,
            Arc::clone(&input_schema),
        )
        .expect("final plan");

        let mut results: Vec<(String, i64)> = execute_plan(&final_plan, ctx.task_ctx())
            .expect("final batches")
            .into_iter()
            .flat_map(|batch| {
                let countries = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .expect("country");
                let sums = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("sum");
                (0..batch.num_rows())
                    .map(|i| (countries.value(i).to_string(), sums.value(i)))
                    .collect::<Vec<_>>()
            })
            .collect();

        assert_eq!(pulled.load(Ordering::SeqCst), expected_pulls);
        results.sort_unstable();
        assert_eq!(
            results,
            vec![
                ("IN".to_string(), 20),
                ("UK".to_string(), 40),
                ("US".to_string(), 40),
            ]
        );
    }
}
