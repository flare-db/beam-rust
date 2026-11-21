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

//! Optimizer rule that rewrites DataFusion [`LogicalPlan::Join`] nodes into [`BeamJoinRel`].

use std::sync::Arc;

use datafusion::common::plan_err;
use datafusion::common::tree_node::Transformed;
use datafusion::error::DataFusionError;
use datafusion::logical_expr::{BinaryExpr, Expr, Extension, LogicalPlan, Operator};
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};

use crate::rel::BeamJoinRel;

/// Rewrites DataFusion [`LogicalPlan::Join`] nodes into [`BeamJoinRel`] extensions.
#[derive(Debug, Default)]
pub(crate) struct BeamJoinRule;

impl OptimizerRule for BeamJoinRule {
    fn name(&self) -> &str {
        "BeamJoinRule"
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
            LogicalPlan::Join(join) => {
                let (on, filter) = if join.on.is_empty() {
                    (
                        join.filter
                            .as_ref()
                            .map(extract_equality_join_keys)
                            .transpose()?
                            .unwrap_or_default(),
                        None,
                    )
                } else {
                    (join.on, join.filter)
                };
                let node = BeamJoinRel::new(
                    join.left,
                    join.right,
                    on,
                    filter,
                    join.join_type,
                    join.schema,
                    join.null_equality,
                )?;
                Ok(Transformed::yes(LogicalPlan::Extension(Extension {
                    node: Arc::new(node),
                })))
            }
            other => Ok(Transformed::no(other)),
        }
    }
}

/// Splits an equality condition into left and right key expressions.
fn extract_equality_join_keys(expression: &Expr) -> Result<Vec<(Expr, Expr)>, DataFusionError> {
    if let Expr::BinaryExpr(BinaryExpr {
        left,
        op: Operator::And,
        right,
    }) = expression
    {
        let mut keys = extract_equality_join_keys(left)?;
        keys.extend(extract_equality_join_keys(right)?);
        return Ok(keys);
    }
    if let Expr::BinaryExpr(BinaryExpr {
        left,
        op: Operator::Eq,
        right,
    }) = expression
    {
        return Ok(vec![((**left).clone(), (**right).clone())]);
    }
    plan_err!("BeamJoinRel supports equality join conditions only; found {expression}")
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_schema::{DataType, Field, Schema};
    use datafusion::catalog::empty::EmptyTable;
    use datafusion::logical_expr::{LogicalPlan, UserDefinedLogicalNodeCore};
    use datafusion::optimizer::{Optimizer, OptimizerContext};
    use datafusion::prelude::SessionContext;

    use crate::rel::BeamJoinRel;
    use crate::rule::BeamRuleSets;

    async fn build_join_plan(sql: &str) -> LogicalPlan {
        let ctx = SessionContext::new();
        let left_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        let right_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("amount", DataType::Int64, false),
        ]));
        ctx.register_table("left", Arc::new(EmptyTable::new(left_schema)))
            .expect("register left");
        ctx.register_table("right", Arc::new(EmptyTable::new(right_schema)))
            .expect("register right");
        let state = ctx.state();
        let plan = state.create_logical_plan(sql).await.expect("logical plan");
        state.optimize(&plan).expect("optimized plan")
    }

    #[tokio::test]
    async fn rewrites_join_into_beam_join_rel() {
        let plan = build_join_plan(
            "SELECT l.id, l.name, r.amount FROM left l JOIN right r ON l.id = r.id",
        )
        .await;
        let optimizer = Optimizer::with_rules(BeamRuleSets::get_rule_sets());
        let optimized = optimizer
            .optimize(plan, &OptimizerContext::new(), |_, _| {})
            .expect("beam rules");

        let LogicalPlan::Extension(root_ext) = &optimized else {
            panic!("expected Extension root, got:\n{optimized}");
        };
        let join_plan = root_ext.node.inputs()[0];
        let LogicalPlan::Extension(join_ext) = join_plan else {
            panic!("expected Extension(BeamJoinRel), got:\n{join_plan}");
        };
        let beam_join = join_ext
            .node
            .as_any()
            .downcast_ref::<BeamJoinRel>()
            .expect("BeamJoinRel node");

        assert_eq!(beam_join.name(), "BeamJoinRel");
        assert_eq!(beam_join.inputs().len(), 2);
        assert_eq!(beam_join.expressions().len(), 2);

        let rebuilt = beam_join
            .with_exprs_and_inputs(
                beam_join.expressions(),
                beam_join.inputs().into_iter().cloned().collect(),
            )
            .expect("rebuild BeamJoinRel");
        assert_eq!(&rebuilt, beam_join);
    }
}
