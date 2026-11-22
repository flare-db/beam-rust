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

//! Hash-partitioned Arrow join transform.

use std::fmt;
use std::sync::{Arc, Mutex};

use arrow_array::RecordBatch;
use arrow_io::{ArrowRecordBatch, ArrowRecordBatchPCollectionExt};
use arrow_schema::{Schema as ArrowSchema, SchemaRef};
use beam::coders::{BeamIterable, DefaultCoder};
use beam::internals::PipelineInternals;
use beam::pipeline::{Pipeline, PipelineError};
use beam::transforms::{
    CoGbkResult, CoGroupByKey, DoFn, KeyedPCollectionTuple, PTransform, ParDo, ProcessContext,
};
use beam::values::{IsBounded, PCollection, PCollectionList};
use beam::{Error, Result};
use datafusion::common::{DataFusionError, NullEquality};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::JoinType;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr_common::metrics;
use datafusion::physical_plan::joins::utils::build_join_schema;
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::repartition::BatchPartitioner;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream};
use datafusion::prelude::SessionContext;
use futures::StreamExt;

/// Partitions two Arrow inputs and connects matching rows with a hash join.
pub(crate) struct Join {
    left_expressions: Vec<Arc<dyn PhysicalExpr>>,
    right_expressions: Vec<Arc<dyn PhysicalExpr>>,
    join_type: JoinType,
    num_partitions: usize,
}

impl Join {
    const DEFAULT_NUM_PARTITIONS: usize = 2;

    /// Creates an equi-join on the left and right key expressions.
    pub(crate) fn new(
        left_expressions: Vec<Arc<dyn PhysicalExpr>>,
        right_expressions: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Self {
        Self {
            left_expressions,
            right_expressions,
            join_type: JoinType::Inner,
            num_partitions: Self::DEFAULT_NUM_PARTITIONS,
        }
    }

    /// Sets the join type. The default is [`JoinType::Inner`].
    pub(crate) fn with_join_type(mut self, join_type: JoinType) -> Self {
        self.join_type = join_type;
        self
    }

    /// Sets the number of hash partitions that each side is shuffled into.
    pub(crate) fn with_num_partitions(mut self, num_partitions: usize) -> Self {
        self.num_partitions = num_partitions;
        self
    }
}

impl PTransform<PCollectionList<ArrowRecordBatch>> for Join {
    type Output = PCollection<ArrowRecordBatch>;

    /// Expands the join into partition, co-group, and hash-join transforms.
    fn expand(&self, input: &PCollectionList<ArrowRecordBatch>) -> Self::Output {
        let (Some(left_rows), Some(right_rows)) = (input.get(0), input.get(1)) else {
            return join_error_output(input.pipeline(), "Join requires two input PCollections");
        };
        let (Some(left_schema), Some(right_schema)) =
            (left_rows.arrow_schema(), right_rows.arrow_schema())
        else {
            return join_error_output(
                input.pipeline(),
                "Join inputs need an Arrow schema; call with_arrow_schema first",
            );
        };

        let (output_schema, _) =
            build_join_schema(left_schema.as_ref(), right_schema.as_ref(), &self.join_type);

        let left_partition = left_rows.apply(
            "Partition left side",
            ParDo::new(PartitionFn::new(
                self.num_partitions,
                self.left_expressions.clone(),
            )),
        );

        let right_partition = right_rows.apply(
            "Partition right side",
            ParDo::new(PartitionFn::new(
                self.num_partitions,
                self.right_expressions.clone(),
            )),
        );

        let tuple =
            KeyedPCollectionTuple::of("left", &left_partition).and("right", &right_partition);

        let grouped = tuple.apply("CoGroupByPartition", CoGroupByKey::new());

        let joined = grouped.apply(
            "HashJoinFn",
            ParDo::new(HashJoinFn::new(
                self.left_expressions.clone(),
                self.right_expressions.clone(),
                left_schema,
                right_schema,
                self.join_type,
            )),
        );

        joined.with_arrow_schema(&Arc::new(output_schema))
    }
}

/// Performs the join on the shuffled batches of one hash partition.
#[derive(Clone)]
struct HashJoinFn {
    left_expressions: Vec<Arc<dyn PhysicalExpr>>,
    right_expressions: Vec<Arc<dyn PhysicalExpr>>,
    left_schema: SchemaRef,
    right_schema: SchemaRef,
    join_type: JoinType,
    context: SessionContext,
}

impl HashJoinFn {
    /// Creates a hash-join function for one shuffled partition.
    fn new(
        left_expressions: Vec<Arc<dyn PhysicalExpr>>,
        right_expressions: Vec<Arc<dyn PhysicalExpr>>,
        left_schema: SchemaRef,
        right_schema: SchemaRef,
        join_type: JoinType,
    ) -> Self {
        Self {
            left_expressions,
            right_expressions,
            left_schema,
            right_schema,
            join_type,
            context: SessionContext::new(),
        }
    }
}

impl DoFn for HashJoinFn {
    type In = (i32, CoGbkResult);
    type Out = ArrowRecordBatch;

    /// Joins both co-grouped inputs and streams each output batch directly to Beam.
    fn process_element(
        &mut self,
        (_partition, grouped): Self::In,
        ctx: &mut ProcessContext<'_, Self::Out>,
    ) -> Result {
        let left = beam_iterable_exec(
            Arc::clone(&self.left_schema),
            grouped.get::<ArrowRecordBatch>("left")?,
        )?;
        let right = beam_iterable_exec(
            Arc::clone(&self.right_schema),
            grouped.get::<ArrowRecordBatch>("right")?,
        )?;

        let on = self
            .left_expressions
            .iter()
            .cloned()
            .zip(self.right_expressions.iter().cloned())
            .collect::<Vec<_>>();

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &self.join_type,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?;

        let plan: Arc<dyn ExecutionPlan> = Arc::new(join);
        let mut stream = plan.execute(0, self.context.task_ctx())?;
        futures::executor::block_on(async {
            while let Some(batch) = stream.next().await {
                ctx.emit(ArrowRecordBatch::new(batch?))?;
            }
            Ok::<(), Error>(())
        })
    }
}

/// Bridges [`BeamIterable`] of Arrow batches into a DataFusion [`PartitionStream`].
struct BeamIterablePartition {
    schema: SchemaRef,
    iterable: Mutex<Option<BeamIterable<ArrowRecordBatch>>>,
}

impl fmt::Debug for BeamIterablePartition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BeamIterablePartition")
            .field("schema", &self.schema)
            .finish()
    }
}

impl PartitionStream for BeamIterablePartition {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
        let stream = match self.iterable.lock() {
            Ok(mut guard) => match guard.take() {
                Some(iterable) => futures::stream::iter(iterable.into_iter().map(|batch| {
                    batch
                        .map(ArrowRecordBatch::into_inner)
                        .map_err(|err| DataFusionError::Execution(err.to_string()))
                }))
                .boxed(),
                None => {
                    futures::stream::once(futures::future::ready(Err(DataFusionError::Execution(
                        "BeamIterablePartition cannot be executed more than once".to_string(),
                    ))))
                    .boxed()
                }
            },
            Err(_) => futures::stream::once(futures::future::ready(Err(
                DataFusionError::Execution("BeamIterablePartition lock was poisoned".to_string()),
            )))
            .boxed(),
        };
        Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            stream,
        ))
    }
}

/// Wraps a [`BeamIterable`] of Arrow batches in a streaming DataFusion [`ExecutionPlan`].
fn beam_iterable_exec(
    schema: SchemaRef,
    iterable: BeamIterable<ArrowRecordBatch>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let partition: Arc<dyn PartitionStream> = Arc::new(BeamIterablePartition {
        schema: Arc::clone(&schema),
        iterable: Mutex::new(Some(iterable)),
    });
    Ok(Arc::new(StreamingTableExec::try_new(
        schema,
        vec![partition],
        None,
        [],
        false,
        None,
    )?))
}

/// Records a construction error and returns a placeholder output for a bad `Join` input.
fn join_error_output(pipeline: &Pipeline, reason: &str) -> PCollection<ArrowRecordBatch> {
    let name = pipeline.scope_name().unwrap_or_default();
    pipeline.record_construction_error(PipelineError::InvalidConstruction {
        transform_id: name.clone(),
        reason: reason.to_string(),
    });
    let coder_id = ArrowRecordBatch::register_coder(pipeline);
    pipeline
        .add_pcollection(&format!("{name}.out"), &coder_id, IsBounded::Bounded)
        .with_arrow_schema(&ArrowSchema::empty())
}

/// Hash-partitions every Arrow RecordBatch by its join keys.
struct PartitionFn {
    num_partitions: usize,
    hash_exprs: Vec<Arc<dyn PhysicalExpr>>,
    partitioner: Option<BatchPartitioner>,
}

impl PartitionFn {
    /// Creates a keyed hash partitioner for Arrow batches.
    fn new(num_partitions: usize, hash_exprs: Vec<Arc<dyn PhysicalExpr>>) -> Self {
        Self {
            num_partitions,
            hash_exprs,
            partitioner: None,
        }
    }

    /// Partitions an Arrow RecordBatch by hashing its join keys.
    ///
    /// Each output contains a partition ID and the subset of rows
    /// belonging to that hash partition.
    fn partition_batch(&mut self, batch: RecordBatch) -> Result<Vec<(i32, RecordBatch)>> {
        let partitioner = self
            .partitioner
            .as_mut()
            .ok_or_else(|| Error::msg("PartitionFn::setup was not called"))?;

        partitioner
            .partition_iter(batch)
            .map_err(Error::from)?
            .map(|piece| {
                piece
                    .map(|(id, batch)| (id as i32, batch))
                    .map_err(Error::from)
            })
            .collect()
    }
}

impl Clone for PartitionFn {
    /// Clones the configuration; the new instance builds its own partitioner in `setup`.
    fn clone(&self) -> Self {
        Self {
            num_partitions: self.num_partitions,
            hash_exprs: self.hash_exprs.clone(),
            partitioner: None,
        }
    }
}

impl DoFn for PartitionFn {
    type In = ArrowRecordBatch;
    type Out = (i32, ArrowRecordBatch);

    /// Creates the hash partitioner before bundle processing.
    fn setup(&mut self) -> Result {
        self.partitioner = Some(
            BatchPartitioner::new_hash_partitioner(
                self.hash_exprs.clone(),
                self.num_partitions,
                metrics::Time::new(),
            )
            .map_err(Error::from)?,
        );
        Ok(())
    }

    /// Emits each hash partition batch with its partition ID.
    fn process_element(
        &mut self,
        batch: Self::In,
        ctx: &mut ProcessContext<'_, Self::Out>,
    ) -> Result {
        for (id, piece) in self.partition_batch(batch.into_inner())? {
            ctx.emit((id, ArrowRecordBatch::new(piece)))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use beam::coders::BeamIterable;
    use datafusion::common::NullEquality;
    use datafusion::physical_expr::expressions::col;
    use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
    use datafusion::prelude::SessionContext;

    use super::*;

    fn id_batch(schema: &SchemaRef, ids: Vec<i64>) -> ArrowRecordBatch {
        let batch = RecordBatch::try_new(Arc::clone(schema), vec![Arc::new(Int64Array::from(ids))])
            .expect("batch");
        ArrowRecordBatch::new(batch)
    }

    #[test]
    fn hash_join_streams_probe_batches_lazily_from_beam_iterable() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let left_iterable = BeamIterable::from_vec(vec![id_batch(&schema, vec![1, 2])]);

        let probe_pulled = Arc::new(AtomicUsize::new(0));
        let pulled_counter = Arc::clone(&probe_pulled);
        let probe_schema = Arc::clone(&schema);
        let right_suffix = (0..3).map(move |idx| {
            pulled_counter.fetch_add(1, Ordering::SeqCst);
            Ok(id_batch(&probe_schema, vec![idx + 1]))
        });
        let right_iterable = BeamIterable::with_suffix(Vec::new(), Box::new(right_suffix));

        let left = beam_iterable_exec(Arc::clone(&schema), left_iterable).expect("left exec");
        let right = beam_iterable_exec(Arc::clone(&schema), right_iterable).expect("right exec");
        assert_eq!(
            probe_pulled.load(Ordering::SeqCst),
            0,
            "probe iterable should not be drained before execution"
        );

        let on = vec![(
            col("id", schema.as_ref()).expect("left col"),
            col("id", schema.as_ref()).expect("right col"),
        )];
        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )
        .expect("hash join");

        let ctx = SessionContext::new();
        let mut stream = join.execute(0, ctx.task_ctx()).expect("execute");
        let mut matched_ids = Vec::new();
        futures::executor::block_on(async {
            while let Some(batch) = stream.next().await {
                let batch = batch.expect("joined batch");
                let ids = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("id col");
                for i in 0..batch.num_rows() {
                    matched_ids.push(ids.value(i));
                }
            }
        });

        assert_eq!(probe_pulled.load(Ordering::SeqCst), 3);
        matched_ids.sort_unstable();
        assert_eq!(matched_ids, vec![1, 2]);
    }
}
