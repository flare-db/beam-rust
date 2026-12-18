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

//! Beam relational nodes translated from DataFusion's logical plan.

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_io::ArrowRecordBatch;
use arrow_schema::SchemaRef;
use beam::Result;
use beam::values::PCollection;
use datafusion::logical_expr::LogicalPlan;

use crate::sql_transform::SqlTransformError;

mod aggregate_rel;
mod filter_rel;
mod join_rel;
mod scan_rel;
mod subquery_alias_rel;
mod utils;

pub(crate) use aggregate_rel::BeamAggregationRel;
pub(crate) use filter_rel::BeamFilterRel;
pub(crate) use join_rel::BeamJoinRel;
pub(crate) use scan_rel::BeamTableScanRel;
pub(crate) use subquery_alias_rel::BeamSubqueryAliasRel;
pub(crate) use utils::BeamSqlRelUtils;

/// A PCollection-backed SQL table: one Arrow PCollection and its schema.
///
/// The table name is the key of the map that holds it.
#[derive(Clone)]
pub(crate) struct BeamPCollectionTable {
    /// Collection that supplies the SQL table rows.
    pub upstream: PCollection<ArrowRecordBatch>,
    /// Arrow schema for each batch in `upstream`.
    pub schema: SchemaRef,
}

/// Inputs available while expanding a translated SQL plan.
pub(crate) struct SqlRelContext<'a> {
    /// Tables keyed by SQL table name.
    pub tables: &'a BTreeMap<String, BeamPCollectionTable>,
    /// Number of hash partitions used when expanding join and grouped aggregation nodes.
    pub partition_size: usize,
    next_transform_id: AtomicUsize,
}

impl<'a> SqlRelContext<'a> {
    /// Creates context for the registered SQL tables.
    pub(crate) fn new(
        tables: &'a BTreeMap<String, BeamPCollectionTable>,
        partition_size: usize,
    ) -> Self {
        Self {
            tables,
            partition_size,
            next_transform_id: AtomicUsize::new(1),
        }
    }

    /// Returns a unique transform name with the requested operation prefix.
    pub(crate) fn transform_name(&self, kind: &str) -> String {
        let id = self.next_transform_id.fetch_add(1, Ordering::Relaxed);
        format!("{kind}_{id}")
    }
}

/// A relational node that can emit a Beam transform graph.
pub(crate) trait BeamRelNode: Send + Sync + Debug {
    /// Expands this node and its inputs into the Beam graph.
    fn build_ptransform(
        &self,
        context: &SqlRelContext<'_>,
    ) -> Result<PCollection<ArrowRecordBatch>>;

    /// Formats this node and its inputs as a tree for plan logging.
    fn explain(&self) -> String;
}

/// Extracts the [`BeamRelNode`] from a Beam logical plan extension node.
pub(crate) fn as_beam_rel(plan: &LogicalPlan) -> Result<&dyn BeamRelNode, SqlTransformError> {
    match plan {
        LogicalPlan::Extension(extension) => {
            let node = extension.node.as_any();
            if let Some(rel) = node.downcast_ref::<BeamTableScanRel>() {
                Ok(rel)
            } else if let Some(rel) = node.downcast_ref::<BeamFilterRel>() {
                Ok(rel)
            } else if let Some(rel) = node.downcast_ref::<BeamJoinRel>() {
                Ok(rel)
            } else if let Some(rel) = node.downcast_ref::<BeamAggregationRel>() {
                Ok(rel)
            } else if let Some(rel) = node.downcast_ref::<BeamSubqueryAliasRel>() {
                Ok(rel)
            } else {
                Err(SqlTransformError::message(format!(
                    "Beam SQL does not support logical plan extension {}",
                    extension.node.name()
                )))
            }
        }
        other => Err(SqlTransformError::message(format!(
            "Beam SQL does not support logical plan node {}",
            other.display()
        ))),
    }
}

/// Validates that every node in `plan` has been rewritten into a supported Beam relational node.
pub(crate) fn validate_beam_plan(plan: &LogicalPlan) -> Result<(), SqlTransformError> {
    as_beam_rel(plan)?;
    for input in plan.inputs() {
        validate_beam_plan(input)?;
    }
    Ok(())
}

/// Indents each line to show parent and child nodes in a plan tree.
pub(crate) fn indent_plan(plan: &str) -> String {
    plan.lines()
        .map(|line| format!("  {line}"))
        .collect::<Vec<_>>()
        .join("\n")
}
