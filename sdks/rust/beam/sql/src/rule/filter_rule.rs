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

//! Optimizer rule that rewrites DataFusion [`LogicalPlan::Filter`] nodes into [`BeamFilterRel`].

use std::sync::Arc;

use datafusion::common::tree_node::Transformed;
use datafusion::error::DataFusionError;
use datafusion::logical_expr::{Extension, LogicalPlan};
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};

use crate::rel::BeamFilterRel;

/// Rewrites DataFusion [`LogicalPlan::Filter`] nodes into [`BeamFilterRel`] extensions.
#[derive(Debug, Default)]
pub(crate) struct BeamFilterRule;

impl OptimizerRule for BeamFilterRule {
    fn name(&self) -> &str {
        "BeamFilterRule"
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
            LogicalPlan::Filter(filter) => {
                let schema = Arc::clone(filter.input.schema());
                let node = BeamFilterRel::new(filter.input, Some(filter.predicate), None, schema);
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
    use datafusion::optimizer::{Optimizer, OptimizerContext, OptimizerRule};
    use datafusion::prelude::SessionContext;

    use crate::rel::BeamFilterRel;
    use crate::rule::BeamFilterRule;

    async fn build_sql_plan(sql: &str) -> LogicalPlan {
        let ctx = SessionContext::new();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        ctx.register_table("t", Arc::new(EmptyTable::new(schema)))
            .expect("register table");
        let state = ctx.state();
        let plan = state.create_logical_plan(sql).await.expect("logical plan");
        state.optimize(&plan).expect("optimized plan")
    }

    #[tokio::test]
    async fn rewrites_logical_filter_into_beam_filter_rel() {
        let plan = build_sql_plan("SELECT id, name FROM t WHERE id > 10").await;
        let optimizer = Optimizer::with_rules(vec![Arc::new(BeamFilterRule)]);
        let optimized = optimizer
            .optimize(plan, &OptimizerContext::new(), |_, _| {})
            .expect("beam filter rule");

        let LogicalPlan::Extension(extension) = &optimized else {
            panic!("expected Extension(BeamFilterRel), got:\n{optimized}");
        };
        let beam_filter = extension
            .node
            .as_any()
            .downcast_ref::<BeamFilterRel>()
            .expect("BeamFilterRel node");

        assert_eq!(beam_filter.name(), "BeamFilterRel");
        assert!(beam_filter.predicate().is_some());
        assert!(beam_filter.projection().is_none());
        assert_eq!(beam_filter.inputs().len(), 1);
        assert_eq!(beam_filter.expressions().len(), 1);
        assert!(matches!(
            beam_filter.input().as_ref(),
            LogicalPlan::TableScan(_)
        ));

        let rebuilt = beam_filter
            .with_exprs_and_inputs(
                beam_filter.expressions(),
                beam_filter.inputs().into_iter().cloned().collect(),
            )
            .expect("rebuild BeamFilterRel");
        assert_eq!(&rebuilt, beam_filter);
    }

    #[tokio::test]
    async fn rewrites_nested_filter_under_projection() {
        let plan = build_sql_plan("SELECT id + 1 AS next_id FROM t WHERE id > 10").await;
        let optimizer = Optimizer::with_rules(vec![Arc::new(BeamFilterRule)]);
        let optimized = optimizer
            .optimize(plan, &OptimizerContext::new(), |_, _| {})
            .expect("beam filter rule");

        let LogicalPlan::Projection(projection) = &optimized else {
            panic!("expected Projection over BeamFilterRel, got:\n{optimized}");
        };
        let LogicalPlan::Extension(extension) = projection.input.as_ref() else {
            panic!(
                "expected Extension(BeamFilterRel) under Projection, got:\n{}",
                projection.input
            );
        };
        let beam_filter = extension
            .node
            .as_any()
            .downcast_ref::<BeamFilterRel>()
            .expect("BeamFilterRel node");
        assert!(beam_filter.predicate().is_some());
    }

    #[tokio::test]
    async fn leaves_non_filter_plan_unmodified() {
        let plan = build_sql_plan("SELECT id FROM t").await;
        let result = BeamFilterRule
            .rewrite(plan, &OptimizerContext::new())
            .expect("rewrite");
        assert!(!result.transformed);
    }
}
