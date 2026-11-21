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

//! Filter and projection translation for Beam SQL.

use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

use arrow_array::{Array, BooleanArray, RecordBatch, RecordBatchOptions};
use arrow_io::{ArrowRecordBatch, ArrowRecordBatchPCollectionExt};
use arrow_schema::SchemaRef;
use arrow_select::filter::filter_record_batch;
use beam::transforms::{DoFn, ParDo, ProcessContext};
use beam::values::PCollection;
use beam::{Error, Result};
use datafusion::common::{DFSchemaRef, plan_err};
use datafusion::logical_expr::{Expr, LogicalPlan, UserDefinedLogicalNodeCore};
use datafusion::physical_expr::PhysicalExpr;

use crate::rel::{BeamRelNode, BeamSqlRelUtils, SqlRelContext, as_beam_rel, indent_plan};

/// Filter and projection node for Beam SQL.
///
/// A single Beam DoFn applies an optional predicate and the output projection to one Arrow Batch.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct BeamFilterRel {
    input: Arc<LogicalPlan>,
    predicate: Option<Expr>,
    projection: Option<Vec<Expr>>,
    schema: DFSchemaRef,
}

impl BeamFilterRel {
    /// Creates a filter with an optional output projection.
    pub(crate) fn new(
        input: Arc<LogicalPlan>,
        predicate: Option<Expr>,
        projection: Option<Vec<Expr>>,
        schema: DFSchemaRef,
    ) -> Self {
        Self {
            input,
            predicate,
            projection,
            schema,
        }
    }

    /// Returns the input logical plan.
    pub(crate) fn input(&self) -> &Arc<LogicalPlan> {
        &self.input
    }

    /// Returns the optional filter predicate.
    pub(crate) fn predicate(&self) -> Option<&Expr> {
        self.predicate.as_ref()
    }

    /// Returns the optional projection expressions.
    pub(crate) fn projection(&self) -> Option<&[Expr]> {
        self.projection.as_deref()
    }
}

impl BeamRelNode for BeamFilterRel {
    /// Compiles the expressions and expands one filter transform.
    fn build_ptransform(
        &self,
        context: &SqlRelContext<'_>,
    ) -> Result<PCollection<ArrowRecordBatch>> {
        let input_rel = as_beam_rel(&self.input).map_err(|err| Error::msg(err.to_string()))?;
        let input = input_rel.build_ptransform(context)?;
        let input_schema = self.input.schema();
        let output_schema = Arc::clone(self.schema.inner());
        let predicate = self
            .predicate
            .as_ref()
            .map(|predicate| BeamSqlRelUtils::compile_expr(predicate, input_schema))
            .transpose()?;
        let projection = self
            .projection
            .as_ref()
            .map(|expressions| {
                expressions
                    .iter()
                    .map(|expression| BeamSqlRelUtils::compile_expr(expression, input_schema))
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;

        let output = input.apply(
            context.transform_name("Filter"),
            ParDo::new(FilterFn {
                predicate,
                projection,
                output_schema: Arc::clone(&output_schema),
            }),
        );
        Ok(output.with_arrow_schema(&output_schema))
    }

    /// Formats the predicate, projection, and child plan for logging.
    fn explain(&self) -> String {
        let predicate = self
            .predicate
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_default();
        let projection = self
            .projection
            .as_ref()
            .map(|expressions| {
                expressions
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();

        let child = as_beam_rel(&self.input)
            .map(BeamRelNode::explain)
            .unwrap_or_else(|_| self.input.display_indent().to_string());
        format!(
            "BeamFilterRel(predicate=[{predicate}], projection=[{projection}])\n{}",
            indent_plan(&child)
        )
    }
}

impl UserDefinedLogicalNodeCore for BeamFilterRel {
    fn name(&self) -> &str {
        "BeamFilterRel"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![self.input.as_ref()]
    }

    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }

    fn expressions(&self) -> Vec<Expr> {
        let mut exprs = Vec::new();
        if let Some(predicate) = &self.predicate {
            exprs.push(predicate.clone());
        }
        if let Some(projection) = &self.projection {
            exprs.extend(projection.iter().cloned());
        }
        exprs
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let predicate = self
            .predicate
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_default();
        let projection = self
            .projection
            .as_ref()
            .map(|expressions| {
                expressions
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();
        write!(
            f,
            "BeamFilterRel: predicate=[{predicate}], projection=[{projection}]"
        )
    }

    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<Expr>,
        inputs: Vec<LogicalPlan>,
    ) -> datafusion::error::Result<Self> {
        let mut inputs_iter = inputs.into_iter();
        let Some(input) = inputs_iter.next() else {
            return plan_err!("BeamFilterRel expects exactly 1 input, got 0");
        };
        if inputs_iter.next().is_some() {
            return plan_err!("BeamFilterRel expects exactly 1 input");
        }
        let input = Arc::new(input);

        let mut exprs_iter = exprs.into_iter();
        let predicate = if self.predicate.is_some() {
            let Some(predicate) = exprs_iter.next() else {
                return plan_err!("BeamFilterRel expected a predicate expression");
            };
            Some(predicate)
        } else {
            None
        };

        let projection = if let Some(existing_projection) = &self.projection {
            let projected: Vec<Expr> = exprs_iter.collect();
            if projected.len() != existing_projection.len() {
                return plan_err!(
                    "BeamFilterRel expected {} projection expressions, got {}",
                    existing_projection.len(),
                    projected.len()
                );
            }
            Some(projected)
        } else {
            if exprs_iter.next().is_some() {
                return plan_err!("BeamFilterRel received unexpected projection expressions");
            }
            None
        };

        let schema = if projection.is_some() {
            Arc::clone(&self.schema)
        } else {
            Arc::clone(input.schema())
        };

        Ok(Self {
            input,
            predicate,
            projection,
            schema,
        })
    }
}

impl PartialOrd for BeamFilterRel {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match self.predicate.partial_cmp(&other.predicate) {
            Some(Ordering::Equal) => match self.projection.partial_cmp(&other.projection) {
                Some(Ordering::Equal) => self.input.partial_cmp(&other.input),
                ord => ord,
            },
            ord => ord,
        }
        .filter(|cmp| *cmp != Ordering::Equal || self == other)
    }
}

/// Applies the compiled predicate and projection to each Arrow batch.
#[derive(Clone)]
struct FilterFn {
    predicate: Option<Arc<dyn PhysicalExpr>>,
    projection: Option<Vec<Arc<dyn PhysicalExpr>>>,
    output_schema: SchemaRef,
}

impl DoFn for FilterFn {
    type In = ArrowRecordBatch;
    type Out = ArrowRecordBatch;

    /// Filters one batch, then emits the projected rows when any remain.
    fn process_element(
        &mut self,
        batch: Self::In,
        ctx: &mut ProcessContext<'_, Self::Out>,
    ) -> Result {
        let filtered = if let Some(predicate) = &self.predicate {
            let values = BeamSqlRelUtils::evaluate_array(predicate, &batch)?;
            let values = values
                .as_any()
                .downcast_ref::<BooleanArray>()
                .ok_or_else(|| {
                    Error::msg(format!(
                        "BeamFilterRel predicate returned {}, expected Boolean",
                        values.data_type()
                    ))
                })?;
            filter_record_batch(&batch, values).map_err(Error::from)?
        } else {
            batch.into_inner()
        };
        if filtered.num_rows() == 0 {
            return Ok(());
        }

        let output = if let Some(projection) = &self.projection {
            let columns = projection
                .iter()
                .map(|expression| BeamSqlRelUtils::evaluate_array(expression, &filtered))
                .collect::<Result<Vec<_>>>()?;
            try_record_batch(
                Arc::clone(&self.output_schema),
                columns,
                filtered.num_rows(),
            )?
        } else {
            filtered
        };
        ctx.emit(ArrowRecordBatch::new(output))
    }
}

/// Builds a projected batch with an explicit row count.
fn try_record_batch(
    output_schema: SchemaRef,
    columns: Vec<arrow_array::ArrayRef>,
    row_count: usize,
) -> Result<RecordBatch> {
    let options = RecordBatchOptions::new().with_row_count(Some(row_count));
    RecordBatch::try_new_with_options(output_schema, columns, &options).map_err(Error::from)
}
