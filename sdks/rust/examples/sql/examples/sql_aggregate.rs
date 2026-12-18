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

//! Joins real NYC TLC trip Parquet data with a license-to-service table, aggregates fare and
//! mileage statistics per ride-share service with `GROUP BY` and `HAVING`, and writes the
//! summary to a file.
//!
//! ```text
//! cd examples/sql
//! cargo run -p sql --example sql_aggregate
//! cat /tmp/sql_aggregate.txt
//! ```

use std::sync::Arc;

use arrow_array::{Array, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_io::{
    ArrowRecordBatch, ArrowRecordBatchPCollectionExt, beam_rows_to_record_batch,
    beam_to_arrow_schema,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use beam::io::parquet::parquetio;
use beam::prelude::*;
use sql::SqlTransform;

const INPUT: &str = "/home/ganesh/beam/sql-data/fhvhv_tripdata_2023-02.parquet";
//"gs://apache-beam-samples/nyc_trip/parquet/fhvhv_tripdata_2023-02.parquet";
const OUTPUT: &str = "/tmp/sql_aggregate.txt";
const BATCH_SIZE: usize = 4096;

const QUERY: &str = r#"
    SELECT
        s.service,
        COUNT(*) AS trip_count,
        SUM(t.trip_miles) AS total_miles,
        AVG(t.trip_miles) AS avg_miles,
        SUM(t.base_passenger_fare + t.tips) AS total_revenue,
        AVG(t.base_passenger_fare) AS avg_fare,
        MAX(t.base_passenger_fare) AS max_fare
    FROM trips t
    JOIN services s ON t.hvfhs_license_num = s.license
    WHERE t.trip_miles > 1.0 AND t.base_passenger_fare > 0.0
    GROUP BY s.service
    HAVING COUNT(*) > 100
"#;

/// Columns of the TLC schema that this example reads.
#[derive(Clone, Debug, BeamRow)]
struct Trip {
    hvfhs_license_num: Option<String>,
    trip_miles: Option<f64>,
    base_passenger_fare: Option<f64>,
    tips: Option<f64>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    beam::logging::init_logging();
    let pipeline = Pipeline::new();

    let trip_schema: SchemaRef =
        Arc::new(beam_to_arrow_schema(Trip::beam_schema()).expect("trip Arrow schema"));

    let trips = pipeline
        .apply("ReadTrips", parquetio::Read::<Trip>::new(INPUT))
        .apply("BatchTrips", BatchElements::new(1, BATCH_SIZE))
        .apply(
            "TripsToArrow",
            Map::new(|rows: Vec<Trip>| {
                ArrowRecordBatch::new(
                    beam_rows_to_record_batch(&rows).expect("trip rows match the Arrow schema"),
                )
            }),
        )
        .with_arrow_schema(&trip_schema);

    let (services_schema, services_batch) = services();
    let services = pipeline
        .apply("CreateServices", Create::new(vec![services_batch]))
        .with_arrow_schema(&services_schema);

    let input = PCollectionTuple::of("trips", &trips).and("services", &services);

    input
        .apply(
            "SqlAggregate",
            SqlTransform::query(QUERY).with_partition_size(4),
        )
        .apply(
            "FormatRows",
            FlatMap::new(|batch: ArrowRecordBatch| {
                let services = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .expect("service");
                let trip_counts = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("trip_count");
                let total_miles = batch
                    .column(2)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .expect("total_miles");
                let avg_miles = batch
                    .column(3)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .expect("avg_miles");
                let total_revenue = batch
                    .column(4)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .expect("total_revenue");
                let avg_fare = batch
                    .column(5)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .expect("avg_fare");
                let max_fare = batch
                    .column(6)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .expect("max_fare");

                (0..batch.num_rows())
                    .map(|index| {
                        format!(
                            "{}: trips={}, total_miles={:.2}, avg_miles={:.2}, \
                             total_revenue=${:.2}, avg_fare=${:.2}, max_fare=${:.2}",
                            services.value(index),
                            trip_counts.value(index),
                            total_miles.value(index),
                            avg_miles.value(index),
                            total_revenue.value(index),
                            avg_fare.value(index),
                            max_fare.value(index),
                        )
                    })
                    .collect::<Vec<_>>()
            }),
        )
        .apply("WriteLines", textio::Write::new(OUTPUT).without_sharding());

    pipeline.run().await?;
    println!("Wrote {OUTPUT}");
    Ok(())
}

/// License-to-service lookup: `(license, service)`.
fn services() -> (SchemaRef, ArrowRecordBatch) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("license", DataType::Utf8, false),
        Field::new("service", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(vec![
                "HV0002", "HV0003", "HV0004", "HV0005",
            ])),
            Arc::new(StringArray::from(vec!["Juno", "Uber", "Via", "Lyft"])),
        ],
    )
    .expect("services batch");
    (schema, ArrowRecordBatch::new(batch))
}
