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

//! Optimizer rule that rewrites DataFusion [`LogicalPlan::SubqueryAlias`] nodes into
//! [`BeamSubqueryAliasRel`].

use std::sync::Arc;

use datafusion::common::tree_node::Transformed;
use datafusion::error::DataFusionError;
use datafusion::logical_expr::{Extension, LogicalPlan};
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};

use crate::rel::BeamSubqueryAliasRel;

/// Rewrites DataFusion [`LogicalPlan::SubqueryAlias`] nodes into [`BeamSubqueryAliasRel`]
/// extensions.
#[derive(Debug, Default)]
pub(crate) struct BeamSubqueryAliasRule;

impl OptimizerRule for BeamSubqueryAliasRule {
    fn name(&self) -> &str {
        "BeamSubqueryAliasRule"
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
            LogicalPlan::SubqueryAlias(alias) => {
                let node = BeamSubqueryAliasRel::new(alias.input, alias.alias, alias.schema);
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

    use crate::rel::BeamSubqueryAliasRel;
    use crate::rule::{BeamSubqueryAliasRule, BeamTableScanRule};

    #[tokio::test]
    async fn rewrites_subquery_alias_into_beam_subquery_alias_rel() {
        let ctx = SessionContext::new();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        ctx.register_table("t", Arc::new(EmptyTable::new(schema)))
            .expect("register table");
        let state = ctx.state();
        let plan = state
            .create_logical_plan("SELECT a.id FROM t a")
            .await
            .expect("logical plan");
        let plan = state.optimize(&plan).expect("optimized plan");

        let optimizer = Optimizer::with_rules(vec![
            Arc::new(BeamTableScanRule),
            Arc::new(BeamSubqueryAliasRule),
        ]);
        let optimized = optimizer
            .optimize(plan, &OptimizerContext::new(), |_, _| {})
            .expect("beam subquery alias rule");

        let LogicalPlan::Extension(extension) = &optimized else {
            panic!("expected Extension(BeamSubqueryAliasRel), got:\n{optimized}");
        };
        let alias = extension
            .node
            .as_any()
            .downcast_ref::<BeamSubqueryAliasRel>()
            .expect("BeamSubqueryAliasRel node");

        assert_eq!(alias.name(), "BeamSubqueryAliasRel");
        assert_eq!(alias.alias().table(), "a");
        assert_eq!(alias.inputs().len(), 1);
        assert!(alias.expressions().is_empty());
        assert!(matches!(alias.input().as_ref(), LogicalPlan::Extension(_)));

        let rebuilt = alias
            .with_exprs_and_inputs(Vec::new(), alias.inputs().into_iter().cloned().collect())
            .expect("rebuild BeamSubqueryAliasRel");
        assert_eq!(&rebuilt, alias);
    }
}
