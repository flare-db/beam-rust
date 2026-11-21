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

//! Optimizer rule that rewrites DataFusion [`LogicalPlan::Projection`] nodes into
//! [`BeamFilterRel`], fusing with an immediate child filter when possible.

use std::sync::Arc;

use datafusion::common::tree_node::Transformed;
use datafusion::error::DataFusionError;
use datafusion::logical_expr::{Extension, LogicalPlan};
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};

use crate::rel::BeamFilterRel;

/// Rewrites DataFusion [`LogicalPlan::Projection`] nodes into [`BeamFilterRel`] extensions.
///
/// When the projection sits directly on top of a filter without an existing projection, the two
/// operators are fused into a single [`BeamFilterRel`].
#[derive(Debug, Default)]
pub(crate) struct BeamProjectionRule;

impl OptimizerRule for BeamProjectionRule {
    fn name(&self) -> &str {
        "BeamProjectionRule"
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
            LogicalPlan::Projection(projection) => {
                let (base, predicate) = match projection.input.as_ref() {
                    LogicalPlan::Extension(extension) => {
                        if let Some(filter) =
                            extension.node.as_any().downcast_ref::<BeamFilterRel>()
                        {
                            if filter.projection().is_none() {
                                (Arc::clone(filter.input()), filter.predicate().cloned())
                            } else {
                                (Arc::clone(&projection.input), None)
                            }
                        } else {
                            (Arc::clone(&projection.input), None)
                        }
                    }
                    LogicalPlan::Filter(filter) => {
                        (Arc::clone(&filter.input), Some(filter.predicate.clone()))
                    }
                    _ => (Arc::clone(&projection.input), None),
                };
                let node =
                    BeamFilterRel::new(base, predicate, Some(projection.expr), projection.schema);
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
    use datafusion::logical_expr::LogicalPlan;
    use datafusion::optimizer::{Optimizer, OptimizerContext};
    use datafusion::prelude::SessionContext;

    use crate::rel::{BeamFilterRel, BeamTableScanRel};
    use crate::rule::{BeamFilterRule, BeamProjectionRule, BeamTableScanRule};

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
    async fn fuses_projection_over_beam_filter_rel() {
        let plan = build_sql_plan("SELECT id + 1 AS next_id FROM t WHERE id > 10").await;
        let optimizer = Optimizer::with_rules(vec![
            Arc::new(BeamTableScanRule),
            Arc::new(BeamFilterRule),
            Arc::new(BeamProjectionRule),
        ]);
        let optimized = optimizer
            .optimize(plan, &OptimizerContext::new(), |_, _| {})
            .expect("beam rules");

        let LogicalPlan::Extension(extension) = &optimized else {
            panic!("expected Extension(BeamFilterRel), got:\n{optimized}");
        };
        let beam_filter = extension
            .node
            .as_any()
            .downcast_ref::<BeamFilterRel>()
            .expect("BeamFilterRel node");

        assert!(beam_filter.predicate().is_some());
        assert!(beam_filter.projection().is_some());

        let LogicalPlan::Extension(child_ext) = beam_filter.input().as_ref() else {
            panic!(
                "expected Extension(BeamTableScanRel) child, got:\n{}",
                beam_filter.input()
            );
        };
        assert!(
            child_ext
                .node
                .as_any()
                .downcast_ref::<BeamTableScanRel>()
                .is_some()
        );
    }

    #[tokio::test]
    async fn rewrites_standalone_projection_into_beam_filter_rel() {
        let plan = build_sql_plan("SELECT id + 1 AS next_id FROM t").await;
        let optimizer = Optimizer::with_rules(vec![
            Arc::new(BeamTableScanRule),
            Arc::new(BeamProjectionRule),
        ]);
        let optimized = optimizer
            .optimize(plan, &OptimizerContext::new(), |_, _| {})
            .expect("beam projection rule");

        let LogicalPlan::Extension(extension) = &optimized else {
            panic!("expected Extension(BeamFilterRel), got:\n{optimized}");
        };
        let beam_filter = extension
            .node
            .as_any()
            .downcast_ref::<BeamFilterRel>()
            .expect("BeamFilterRel node");

        assert!(beam_filter.predicate().is_none());
        assert!(beam_filter.projection().is_some());
    }
}
