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

//! DataFusion optimizer rules that rewrite logical plans into Beam relational nodes.

mod aggregate_rule;
mod filter_rule;
mod join_rule;
mod projection_rule;
mod scan_rule;
mod subquery_alias_rule;

use std::sync::Arc;

use datafusion::optimizer::OptimizerRule;

pub(crate) use aggregate_rule::BeamAggregateRule;
pub(crate) use filter_rule::BeamFilterRule;
pub(crate) use join_rule::BeamJoinRule;
pub(crate) use projection_rule::BeamProjectionRule;
pub(crate) use scan_rule::BeamTableScanRule;
pub(crate) use subquery_alias_rule::BeamSubqueryAliasRule;

pub struct BeamRuleSets;

impl BeamRuleSets {
    pub fn get_rule_sets() -> Vec<Arc<dyn OptimizerRule + Send + Sync>> {
        vec![
            Arc::new(BeamTableScanRule),
            Arc::new(BeamSubqueryAliasRule),
            Arc::new(BeamFilterRule),
            Arc::new(BeamProjectionRule),
            Arc::new(BeamJoinRule),
            Arc::new(BeamAggregateRule),
        ]
    }
}
