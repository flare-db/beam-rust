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

//! Aggregation translation for Beam SQL.

use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

use arrow_io::{ArrowRecordBatch, ArrowRecordBatchPCollectionExt};
use beam::values::{IsBounded, PCollection};
use beam::windowing::is_globally_windowed;
use beam::{Error, Result};
use datafusion::common::{DFSchema, DFSchemaRef, plan_err};
use datafusion::execution::context::ExecutionProps;
use datafusion::logical_expr::expr::physical_name;
use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion::logical_expr::{Expr, LogicalPlan, UserDefinedLogicalNodeCore};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::aggregate::{AggregateFunctionExpr, LoweredAggregateBuilder};
use datafusion::physical_plan::aggregates::PhysicalGroupBy;

use crate::rel::{BeamRelNode, BeamSqlRelUtils, SqlRelContext, as_beam_rel, indent_plan};
use crate::transform::aggregate::Aggregate;

/// SQL grouped or global aggregation node.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct BeamAggregationRel {
    input: Arc<LogicalPlan>,
    group_expressions: Vec<Expr>,
    aggregate_expressions: Vec<Expr>,
    output_schema: DFSchemaRef,
}

impl BeamAggregationRel {
    /// Validates DataFusion aggregate expressions and builds a [`BeamAggregationRel`].
    pub(crate) fn new(
        input: Arc<LogicalPlan>,
        group_expressions: Vec<Expr>,
        aggregate_expressions: Vec<Expr>,
        output_schema: DFSchemaRef,
    ) -> datafusion::error::Result<Self> {
        if group_expressions.is_empty() && aggregate_expressions.is_empty() {
            return plan_err!(
                "BeamAggregationRel requires at least one grouping or aggregate expression"
            );
        }
        if group_expressions
            .iter()
            .any(|expr| matches!(expr, Expr::GroupingSet(_)))
        {
            return plan_err!("BeamAggregationRel does not support GROUPING SETS, CUBE, or ROLLUP");
        }
        aggregate_expressions
            .iter()
            .try_for_each(validate_aggregate_expr)?;

        Ok(Self {
            input,
            group_expressions,
            aggregate_expressions,
            output_schema,
        })
    }

    #[cfg(test)]
    pub(crate) fn group_expressions(&self) -> &[Expr] {
        &self.group_expressions
    }

    #[cfg(test)]
    pub(crate) fn aggregate_expressions(&self) -> &[Expr] {
        &self.aggregate_expressions
    }

    /// Formats the grouping and aggregate expression lists for plan explain output.
    fn format_clauses(&self) -> (String, String) {
        (
            BeamSqlRelUtils::format_expr_list(&self.group_expressions),
            BeamSqlRelUtils::format_expr_list(&self.aggregate_expressions),
        )
    }
}

/// Rejects aggregate modifiers (`DISTINCT`, `ORDER BY`) that have no physical path yet.
fn validate_aggregate_expr(expr: &Expr) -> datafusion::error::Result<()> {
    let Expr::AggregateFunction(agg_fn) = BeamSqlRelUtils::strip_aliases(expr) else {
        return plan_err!("BeamAggregationRel expected AggregateFunction, found {expr}");
    };
    if agg_fn.params.distinct {
        return plan_err!(
            "BeamAggregationRel does not support DISTINCT aggregate {}",
            agg_fn.func.name()
        );
    }
    if !agg_fn.params.order_by.is_empty() {
        return plan_err!(
            "BeamAggregationRel does not support ORDER BY inside aggregate {}",
            agg_fn.func.name()
        );
    }
    Ok(())
}

/// Compiles logical `GROUP BY` expressions into DataFusion's [`PhysicalGroupBy`].
fn compile_group_by_exprs(
    group_expressions: &[Expr],
    input_schema: &DFSchemaRef,
) -> Result<PhysicalGroupBy> {
    if group_expressions.is_empty() {
        return Ok(PhysicalGroupBy::new(vec![], vec![], vec![], false));
    }

    let physical_groups = group_expressions
        .iter()
        .map(|expr| {
            let physical = BeamSqlRelUtils::compile_expr(expr, input_schema)?;
            let alias = physical_name(expr).map_err(Error::from)?;
            Ok((physical, alias))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(PhysicalGroupBy::new_single(physical_groups))
}

/// Physical aggregate functions paired with their optional `FILTER (WHERE ...)` predicates.
struct CompiledAggregates {
    functions: Vec<Arc<AggregateFunctionExpr>>,
    filters: Vec<Option<Arc<dyn PhysicalExpr>>>,
}

/// Lowers logical aggregate calls into physical [`AggregateFunctionExpr`]s and `FILTER` clauses.
fn compile_aggregates(
    aggregate_expressions: &[Expr],
    input_schema: &DFSchema,
) -> Result<CompiledAggregates> {
    let arrow_schema = input_schema.inner().as_ref();
    let execution_props = ExecutionProps::new();
    let planning_ctx = PhysicalPlanningContext::default();

    let (functions, filters) = aggregate_expressions
        .iter()
        .map(|expr| {
            let lowered = LoweredAggregateBuilder::new(
                expr,
                input_schema,
                arrow_schema,
                &execution_props,
                &planning_ctx,
            )
            .build()
            .map_err(Error::from)?;
            Ok((lowered.aggregate, lowered.filter))
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .unzip();

    Ok(CompiledAggregates { functions, filters })
}

impl BeamRelNode for BeamAggregationRel {
    /// Expands the aggregation into partial-aggregate, shuffle, and final-aggregate transforms.
    fn build_ptransform(
        &self,
        context: &SqlRelContext<'_>,
    ) -> Result<PCollection<ArrowRecordBatch>> {
        if context.partition_size == 0 {
            return Err(Error::msg("partition_size must be greater than zero"));
        }

        let input_rel = as_beam_rel(&self.input).map_err(|err| Error::msg(err.to_string()))?;
        let input = input_rel.build_ptransform(context)?;
        // An unbounded global window with the default trigger never closes, so GroupByKey never
        // emits any output.
        if input.is_bounded() != IsBounded::Bounded && is_globally_windowed(&input) {
            return Err(Error::msg(
                "Unbounded input with global windowing and default trigger is not supported \
                 in Beam SQL aggregations",
            ));
        }

        let input_schema = self.input.schema();
        let group_by = compile_group_by_exprs(&self.group_expressions, input_schema)?;
        let CompiledAggregates { functions, filters } =
            compile_aggregates(&self.aggregate_expressions, input_schema.as_ref())?;

        let output_schema = Arc::clone(self.output_schema.inner());
        let aggregated = input.apply(
            context.transform_name("Aggregate"),
            Aggregate::new(
                group_by,
                functions,
                filters,
                Arc::clone(&output_schema),
                context.partition_size,
            ),
        );
        Ok(aggregated.with_arrow_schema(&output_schema))
    }

    fn explain(&self) -> String {
        let (group, aggr) = self.format_clauses();
        let child = as_beam_rel(&self.input)
            .map(BeamRelNode::explain)
            .unwrap_or_else(|_| self.input.display_indent().to_string());
        format!(
            "BeamAggregationRel(group=[{group}], aggr=[{aggr}])\n{}",
            indent_plan(&child)
        )
    }
}

impl UserDefinedLogicalNodeCore for BeamAggregationRel {
    fn name(&self) -> &str {
        "BeamAggregationRel"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![self.input.as_ref()]
    }

    fn schema(&self) -> &DFSchemaRef {
        &self.output_schema
    }

    fn expressions(&self) -> Vec<Expr> {
        self.group_expressions
            .iter()
            .chain(self.aggregate_expressions.iter())
            .cloned()
            .collect()
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (group, aggr) = self.format_clauses();
        write!(f, "BeamAggregationRel: group=[{group}], aggr=[{aggr}]")
    }

    fn with_exprs_and_inputs(
        &self,
        mut exprs: Vec<Expr>,
        inputs: Vec<LogicalPlan>,
    ) -> datafusion::error::Result<Self> {
        let [input]: [LogicalPlan; 1] = inputs.try_into().map_err(|inputs: Vec<LogicalPlan>| {
            datafusion::common::plan_datafusion_err!(
                "BeamAggregationRel expects 1 input, got {}",
                inputs.len()
            )
        })?;

        let expected = self.group_expressions.len() + self.aggregate_expressions.len();
        if exprs.len() != expected {
            return plan_err!(
                "BeamAggregationRel expected {expected} expressions, got {}",
                exprs.len()
            );
        }

        let aggregate_expressions = exprs.split_off(self.group_expressions.len());
        let group_expressions = exprs;

        Self::new(
            Arc::new(input),
            group_expressions,
            aggregate_expressions,
            Arc::clone(&self.output_schema),
        )
    }
}

impl PartialOrd for BeamAggregationRel {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match self.group_expressions.partial_cmp(&other.group_expressions) {
            Some(Ordering::Equal) => match self
                .aggregate_expressions
                .partial_cmp(&other.aggregate_expressions)
            {
                Some(Ordering::Equal) => self.input.partial_cmp(&other.input),
                ord => ord,
            },
            ord => ord,
        }
        .filter(|cmp| *cmp != Ordering::Equal || self == other)
    }
}
