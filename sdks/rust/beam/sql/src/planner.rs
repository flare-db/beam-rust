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
//! DataFusion query planning for Beam SQL.
//!
//! The planner registers input table schemas as empty DataFusion tables. It uses those schemas to
//! resolve names, optimize each query, and rewrite supported logical nodes into Beam relational
//! extensions via [`BeamRuleSets`].

use std::collections::BTreeMap;
use std::sync::Arc;

use datafusion::catalog::empty::EmptyTable;
use datafusion::logical_expr::LogicalPlan;
use datafusion::optimizer::{Optimizer, OptimizerContext};
use datafusion::prelude::SessionContext;

use crate::rel::{BeamPCollectionTable, as_beam_rel, validate_beam_plan};
use crate::rule::BeamRuleSets;
use crate::sql_transform::SqlTransformError;

/// Plans SQL queries against registered Arrow table schemas.
#[derive(Clone)]
pub struct DataFusionQueryPlanner {
    ctx: SessionContext,
}

impl DataFusionQueryPlanner {
    /// Registers the table names and schemas for query planning.
    pub fn new(tables: &BTreeMap<String, BeamPCollectionTable>) -> Result<Self, SqlTransformError> {
        let ctx = SessionContext::new();
        for (name, table) in tables {
            ctx.register_table(
                name.as_str(),
                Arc::new(EmptyTable::new(Arc::clone(&table.schema))),
            )?;
        }
        Ok(Self { ctx })
    }

    /// Parses, optimizes, and rewrites a SQL query into a validated Beam logical plan.
    pub async fn build_plan(&self, sql_statement: &str) -> Result<LogicalPlan, SqlTransformError> {
        tracing::info!("SQL:\n{sql_statement}");
        let state = self.ctx.state();

        let logical_plan = state.create_logical_plan(sql_statement).await?;
        let optimized_logical_plan = state.optimize(&logical_plan)?;
        tracing::info!("SQLPlan>\n{optimized_logical_plan}");
        // Re-write Datafusion logical plans into BeamRelNodes
        let optimizer = Optimizer::with_rules(BeamRuleSets::get_rule_sets());
        let plan =
            optimizer.optimize(optimized_logical_plan, &OptimizerContext::new(), |_, _| {})?;
        validate_beam_plan(&plan)?;
        let root = as_beam_rel(&plan)?;
        tracing::info!("BEAMPlan>\n{}", root.explain());
        Ok(plan)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use arrow_io::ArrowRecordBatch;
    use arrow_schema::{DataType, Field, Schema};
    use beam::pipeline::Pipeline;
    use beam::transforms::Create;

    use crate::planner::DataFusionQueryPlanner;
    use crate::rel::{BeamPCollectionTable, validate_beam_plan};

    fn planner_with_table() -> DataFusionQueryPlanner {
        let pipeline = Pipeline::new();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        let upstream = pipeline.apply("Create", Create::new(Vec::<ArrowRecordBatch>::new()));
        let tables = BTreeMap::from([("t".to_string(), BeamPCollectionTable { upstream, schema })]);
        DataFusionQueryPlanner::new(&tables).expect("planner")
    }

    #[tokio::test]
    async fn builds_validated_beam_plan_for_supported_query() {
        let planner = planner_with_table();
        let plan = planner
            .build_plan("SELECT id + 1 AS next_id FROM t WHERE id > 10")
            .await
            .expect("beam plan");
        validate_beam_plan(&plan).expect("all nodes should be Beam extensions");
    }

    #[tokio::test]
    async fn builds_validated_beam_plan_for_aggregate_query() {
        let planner = planner_with_table();
        let plan = planner
            .build_plan("SELECT id, COUNT(*) FROM t GROUP BY id")
            .await
            .expect("beam aggregate plan");
        validate_beam_plan(&plan).expect("all nodes should be Beam extensions");
    }

    #[tokio::test]
    async fn rejects_unsupported_logical_plan_nodes() {
        let planner = planner_with_table();
        let err = planner
            .build_plan("SELECT id FROM t ORDER BY id")
            .await
            .expect_err("sort should be rejected");
        assert!(
            err.to_string()
                .contains("Beam SQL does not support logical plan node"),
            "unexpected error: {err}"
        );
    }
}
