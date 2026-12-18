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

//! Optimizer rule that rewrites DataFusion [`LogicalPlan::Aggregate`] nodes into
//! [`BeamAggregationRel`].

use std::sync::Arc;

use datafusion::common::tree_node::Transformed;
use datafusion::error::DataFusionError;
use datafusion::logical_expr::{Extension, LogicalPlan};
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};

use crate::rel::BeamAggregationRel;

/// Rewrites DataFusion [`LogicalPlan::Aggregate`] nodes into [`BeamAggregationRel`] extensions.
#[derive(Debug, Default)]
pub(crate) struct BeamAggregateRule;

impl OptimizerRule for BeamAggregateRule {
    fn name(&self) -> &str {
        "BeamAggregateRule"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>, DataFusionError> {
        match plan {
            LogicalPlan::Aggregate(aggregate) => {
                let node = BeamAggregationRel::new(
                    aggregate.input,
                    aggregate.group_expr,
                    aggregate.aggr_expr,
                    aggregate.schema,
                )?;
                Ok(Transformed::yes(LogicalPlan::Extension(Extension {
                    node: Arc::new(node),
                })))
            }
            other => Ok(Transformed::no(other)),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_schema::{DataType, Field, Schema};
    use datafusion::catalog::empty::EmptyTable;
    use datafusion::logical_expr::{LogicalPlan, UserDefinedLogicalNodeCore};
    use datafusion::optimizer::{Optimizer, OptimizerContext};
    use datafusion::prelude::SessionContext;

    use crate::rel::BeamAggregationRel;
    use crate::rule::BeamRuleSets;

    async fn build_aggregate_plan(sql: &str) -> LogicalPlan {
        let ctx = SessionContext::new();
        let sales_schema = Arc::new(Schema::new(vec![
            Field::new("country", DataType::Utf8, false),
            Field::new("amount", DataType::Int64, false),
        ]));
        ctx.register_table("sales", Arc::new(EmptyTable::new(sales_schema)))
            .expect("register sales");
        let state = ctx.state();
        let plan = state.create_logical_plan(sql).await.expect("logical plan");
        state.optimize(&plan).expect("optimized plan")
    }

    fn find_aggregation_rel(plan: &LogicalPlan) -> Option<&BeamAggregationRel> {
        if let LogicalPlan::Extension(ext) = plan
            && let Some(agg) = ext.node.as_any().downcast_ref::<BeamAggregationRel>()
        {
            return Some(agg);
        }
        plan.inputs().into_iter().find_map(find_aggregation_rel)
    }

    #[tokio::test]
    async fn rewrites_aggregate_into_beam_aggregation_rel() {
        let plan =
            build_aggregate_plan("SELECT country, SUM(amount) FROM sales GROUP BY country").await;
        let optimizer = Optimizer::with_rules(BeamRuleSets::get_rule_sets());
        let optimized = optimizer
            .optimize(plan, &OptimizerContext::new(), |_, _| {})
            .expect("beam rules");

        let beam_agg = find_aggregation_rel(&optimized)
            .unwrap_or_else(|| panic!("expected BeamAggregationRel in plan:\n{optimized}"));

        assert_eq!(beam_agg.name(), "BeamAggregationRel");
        assert_eq!(beam_agg.inputs().len(), 1);
        assert_eq!(beam_agg.group_expressions().len(), 1);
        assert_eq!(beam_agg.aggregate_expressions().len(), 1);
        assert_eq!(beam_agg.expressions().len(), 2);

        let rebuilt = beam_agg
            .with_exprs_and_inputs(
                beam_agg.expressions(),
                beam_agg.inputs().into_iter().cloned().collect(),
            )
            .expect("rebuild BeamAggregationRel");
        assert_eq!(&rebuilt, beam_agg);
    }
}
