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

//! Optimizer rule that rewrites DataFusion [`LogicalPlan::TableScan`] nodes into
//! [`BeamTableScanRel`].

use std::sync::Arc;

use datafusion::common::tree_node::Transformed;
use datafusion::error::DataFusionError;
use datafusion::logical_expr::{Extension, LogicalPlan};
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};

use crate::rel::BeamTableScanRel;

/// Rewrites DataFusion [`LogicalPlan::TableScan`] nodes into [`BeamTableScanRel`] extensions.
#[derive(Debug, Default)]
pub(crate) struct BeamTableScanRule;

impl OptimizerRule for BeamTableScanRule {
    fn name(&self) -> &str {
        "BeamTableScanRule"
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
            LogicalPlan::TableScan(scan) if scan.filters.is_empty() && scan.fetch.is_none() => {
                let node = BeamTableScanRel::new(
                    scan.table_name.table().to_string(),
                    scan.projection,
                    scan.projected_schema,
                );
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

    use crate::rel::BeamTableScanRel;
    use crate::rule::BeamTableScanRule;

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
    async fn rewrites_table_scan_into_beam_table_scan_rel() {
        let plan = build_sql_plan("SELECT id FROM t").await;
        let optimizer = Optimizer::with_rules(vec![Arc::new(BeamTableScanRule)]);
        let optimized = optimizer
            .optimize(plan, &OptimizerContext::new(), |_, _| {})
            .expect("beam table scan rule");

        let LogicalPlan::Extension(extension) = &optimized else {
            panic!("expected Extension(BeamTableScanRel), got:\n{optimized}");
        };
        let scan = extension
            .node
            .as_any()
            .downcast_ref::<BeamTableScanRel>()
            .expect("BeamTableScanRel node");

        assert_eq!(scan.name(), "BeamTableScanRel");
        assert!(scan.inputs().is_empty());
        assert!(scan.expressions().is_empty());
        assert_eq!(scan.schema().fields().len(), 1);

        let rebuilt = scan
            .with_exprs_and_inputs(Vec::new(), Vec::new())
            .expect("rebuild BeamTableScanRel");
        assert_eq!(&rebuilt, scan);
    }
}
