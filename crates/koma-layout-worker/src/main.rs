//! Line-oriented adapter. Model paths and offline modes are process settings.
//! Requests are multiplexed by id so a small inference pool can feed a bounded
//! post-processing pool without starting another model process.
use anyhow::{ensure, Context, Result};
use koma_layout::{validate_device, Engine, Options, Panel, PreparedPage, ReadingOrder, GRID_SIZE};
use serde_json::{json, Value};
use std::{
    io::{self, BufRead, Write},
    path::PathBuf,
    sync::{mpsc, Arc, Mutex},
    thread,
    time::Instant,
};

const PROTOCOL_VERSION: u32 = 1;

fn parse_thread_count(value: &str, flag: &str) -> Result<usize> {
    let count = value
        .parse::<usize>()
        .with_context(|| format!("{flag} must be a positive integer"))?;
    ensure!(count > 0, "{flag} must be a positive integer");
    Ok(count)
}

fn environment_thread_count(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&count| count > 0)
        .unwrap_or(default)
}

fn default_protocol_version() -> u32 {
    PROTOCOL_VERSION
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum Source {
    Image { image: PathBuf },
    Polygons { panels: Vec<Panel> },
}

#[derive(serde::Deserialize)]
struct Request {
    #[serde(default = "default_protocol_version")]
    protocol_version: u32,
    #[serde(default)]
    id: u64,
    #[serde(flatten)]
    source: Source,
    #[serde(default)]
    threshold: f64,
    #[serde(default)]
    debug: bool,
    #[serde(default)]
    trace: bool,
    #[serde(default)]
    thresholds: Option<Vec<f64>>,
}

fn validate_protocol(request: &Request) -> Result<()> {
    ensure!(
        request.protocol_version == PROTOCOL_VERSION,
        "unsupported worker protocol version {}",
        request.protocol_version
    );
    Ok(())
}

impl Request {
    fn order_only(&self, panels: &[Panel]) -> Result<Value> {
        ensure!(self.thresholds.is_none(), "thresholds require an image");
        Ok(json!({"reading_order": ReadingOrder::from_panels(panels)?}))
    }

    fn respond(self, page: &PreparedPage, started: Instant) -> Result<Value> {
        if let Some(ts) = self.thresholds {
            ensure!(!ts.is_empty(), "empty thresholds");
            let grids = ts
                .into_iter()
                .map(|t| page.decode_grid(t))
                .collect::<Result<Vec<_>>>()?;
            return Ok(json!({"image_size":page.image_size(),"grid_size":GRID_SIZE,"grids":grids}));
        }
        let threshold = if self.threshold == 0. {
            0.02
        } else {
            self.threshold
        };
        let mut body = serde_json::to_value(page.decode(
            threshold,
            Options {
                trace: self.trace,
                debug: self.debug,
            },
        )?)?;
        if self.trace {
            body["total_ms"] = json!(started.elapsed().as_secs_f64() * 1000.);
        }
        Ok(body)
    }
}

struct PostJob {
    request: Request,
    page: PreparedPage,
    started: Instant,
}

fn response(id: u64, result: Result<Value>) -> Value {
    match result {
        Ok(body) => {
            json!({"protocol_version": PROTOCOL_VERSION, "id": id, "ok": true, "body": body})
        }
        Err(error) => {
            json!({"protocol_version": PROTOCOL_VERSION, "id": id, "ok": false, "error": format!("{error:#}")})
        }
    }
}

fn postprocess_workers(
    count: usize,
    post_rx: mpsc::Receiver<PostJob>,
    response_tx: mpsc::Sender<Value>,
) -> Vec<thread::JoinHandle<()>> {
    let post_rx = Arc::new(Mutex::new(post_rx));
    (0..count)
        .map(|_| {
            let post_rx = Arc::clone(&post_rx);
            let response_tx = response_tx.clone();
            thread::spawn(move || loop {
                let job = match post_rx.lock().expect("postprocess queue poisoned").recv() {
                    Ok(job) => job,
                    Err(_) => return,
                };
                let id = job.request.id;
                let result = job.request.respond(&job.page, job.started);
                if response_tx.send(response(id, result)).is_err() {
                    return;
                }
            })
        })
        .collect()
}

fn inference_worker(
    weights: PathBuf,
    ocr: Option<PathBuf>,
    tta: bool,
    freeze: Option<PathBuf>,
    device: Option<String>,
    request_rx: Arc<Mutex<mpsc::Receiver<Request>>>,
    post_tx: mpsc::SyncSender<PostJob>,
    response_tx: mpsc::Sender<Value>,
) {
    let mut engine = None;

    loop {
        let request = match request_rx.lock().expect("request queue poisoned").recv() {
            Ok(request) => request,
            Err(_) => break,
        };
        let id = request.id;
        let image = match &request.source {
            Source::Image { image } => image,
            Source::Polygons { panels } => {
                if response_tx
                    .send(response(id, request.order_only(panels)))
                    .is_err()
                {
                    break;
                }
                continue;
            }
        };
        let result = (|| -> Result<(Instant, PreparedPage)> {
            let (started, page) = if let Some(ref ocr) = ocr {
                let engine = match &mut engine {
                    Some(engine) => engine,
                    slot => slot.insert(
                        Engine::new_with_device(&weights, ocr, device.as_deref())?.with_tta(tta),
                    ),
                };
                (Instant::now(), engine.prepare(image)?)
            } else {
                (Instant::now(), PreparedPage::replay(image)?)
            };
            if let Some(dir) = &freeze {
                let mut name = image.file_name().context("expected image file")?.to_owned();
                name.push(".bin");
                page.freeze(&dir.join(name))?;
            }
            Ok((started, page))
        })();
        match result {
            Ok((started, page)) => {
                let job = PostJob {
                    request,
                    page,
                    started,
                };
                if post_tx.send(job).is_err() {
                    break;
                }
            }
            Err(error) => {
                if response_tx.send(response(id, Err(error))).is_err() {
                    break;
                }
            }
        }
    }
}

fn run_inference_pool(
    weights: PathBuf,
    ocr: Option<PathBuf>,
    tta: bool,
    freeze: Option<PathBuf>,
    device: Option<String>,
    inference_threads: Option<usize>,
    postprocess_threads: Option<usize>,
    request_rx: mpsc::Receiver<Request>,
    response_tx: mpsc::Sender<Value>,
) -> Result<()> {
    let inference_count = inference_threads
        .unwrap_or_else(|| environment_thread_count("KOMA_LAYOUT_INFERENCE_THREADS", 1));
    let post_count = postprocess_threads
        .unwrap_or_else(|| environment_thread_count("KOMA_LAYOUT_POSTPROCESS_THREADS", 2));
    let (post_tx, post_rx) = mpsc::sync_channel::<PostJob>(post_count * 2);
    let post_handles = postprocess_workers(post_count, post_rx, response_tx.clone());
    let request_rx = Arc::new(Mutex::new(request_rx));
    let mut inference_handles = Vec::with_capacity(inference_count);
    for _ in 0..inference_count {
        let request_rx = Arc::clone(&request_rx);
        let post_tx = post_tx.clone();
        let response_tx = response_tx.clone();
        let weights = weights.clone();
        let ocr = ocr.clone();
        let freeze = freeze.clone();
        let device = device.clone();
        inference_handles.push(thread::spawn(move || {
            inference_worker(
                weights,
                ocr,
                tta,
                freeze,
                device,
                request_rx,
                post_tx,
                response_tx,
            )
        }));
    }
    drop(post_tx);
    for handle in inference_handles {
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("inference worker panicked"))?;
    }

    for handle in post_handles {
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("postprocess worker panicked"))?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let weights = args.next().context("expected U-Net ONNX path")?;
    let replay = weights == "--replay";
    let ocr = if replay {
        None
    } else {
        Some(PathBuf::from(
            args.next().context("expected OCR ONNX path")?,
        ))
    };
    let weights = PathBuf::from(weights);
    let mut freeze = None;
    let mut tta = false;
    let mut device = None;
    let mut inference_threads = None;
    let mut postprocess_threads = None;
    while let Some(flag) = args.next() {
        if flag == "--freeze" && !replay {
            freeze = Some(PathBuf::from(
                args.next().context("expected freeze directory")?,
            ));
        } else if flag == "--tta" && !replay {
            tta = true;
        } else if flag == "--device" && !replay {
            let value = args.next().context("expected device")?;
            let value = value.to_str().context("device must be valid UTF-8")?;
            validate_device(value)?;
            device = Some(value.to_owned());
        } else if flag == "--inference-threads" {
            let value = args.next().context("expected inference thread count")?;
            let value = value
                .to_str()
                .context("inference thread count must be valid UTF-8")?;
            inference_threads = Some(parse_thread_count(value, "--inference-threads")?);
        } else if flag == "--postprocess-threads" {
            let value = args.next().context("expected postprocess thread count")?;
            let value = value
                .to_str()
                .context("postprocess thread count must be valid UTF-8")?;
            postprocess_threads = Some(parse_thread_count(value, "--postprocess-threads")?);
        } else {
            anyhow::bail!("unknown option {flag:?}");
        }
    }

    let (request_tx, request_rx) = mpsc::sync_channel::<Request>(32);
    let (response_tx, response_rx) = mpsc::channel::<Value>();
    let inference = thread::spawn(move || {
        run_inference_pool(
            weights,
            ocr,
            tta,
            freeze,
            device,
            inference_threads,
            postprocess_threads,
            request_rx,
            response_tx,
        )
    });
    let writer = thread::spawn(move || -> Result<()> {
        let stdout = io::stdout();
        let mut out = stdout.lock();
        for value in response_rx {
            writeln!(out, "{value}")?;
            out.flush()?;
        }
        Ok(())
    });

    let stdin = io::stdin();
    let mut input_error: Option<anyhow::Error> = None;
    for line in stdin.lock().lines() {
        let line = line?;
        let request: Request = match serde_json::from_str(&line) {
            Ok(request) => request,
            Err(error) => {
                input_error = Some(error.into());
                break;
            }
        };
        if let Err(error) = validate_protocol(&request) {
            input_error = Some(error);
            break;
        }
        if request_tx.send(request).is_err() {
            break;
        }
    }
    drop(request_tx);
    let inference_result = inference
        .join()
        .map_err(|_| anyhow::anyhow!("inference worker panicked"))?;
    let writer_result = writer
        .join()
        .map_err(|_| anyhow::anyhow!("response writer panicked"))?;
    if let Some(error) = input_error {
        return Err(error);
    }
    inference_result?;
    writer_result
}

#[cfg(test)]
mod protocol_tests {
    use super::*;

    #[test]
    fn v1_request_defaults_are_backward_compatible() {
        let request: Request = serde_json::from_str(r#"{"image":"page.png"}"#).unwrap();
        assert_eq!(request.protocol_version, PROTOCOL_VERSION);
        assert_eq!(request.id, 0);
        assert_eq!(request.threshold, 0.);
        assert!(!request.debug);
        assert!(!request.trace);
        assert!(request.thresholds.is_none());
    }

    #[test]
    fn edited_polygons_bypass_image_loading_and_report_invalid_geometry() {
        let (tx, rx) = mpsc::channel();
        let (post, jobs) = mpsc::sync_channel(2);
        let (out, results) = mpsc::channel();
        for line in [
            r#"{"id":8,"panels":[{"points":[]}]}"#,
            r#"{"id":9,"panels":[{"points":[{"x":0,"y":0},{"x":100,"y":0},{"x":0,"y":100}]},{"points":[{"x":100,"y":0},{"x":200,"y":0},{"x":100,"y":100}]}]}"#,
        ] {
            tx.send(serde_json::from_str(line).unwrap()).unwrap();
        }
        drop(tx);
        inference_worker(
            PathBuf::new(),
            None,
            false,
            None,
            None,
            Arc::new(Mutex::new(rx)),
            post,
            out,
        );
        assert!(jobs.try_recv().is_err());
        let invalid = results.recv().unwrap();
        assert_eq!(invalid["id"], 8);
        assert_eq!(invalid["ok"], false);
        assert_eq!(
            results.recv().unwrap(),
            json!({
                "protocol_version": 1, "id": 9, "ok": true,
                "body": {"reading_order": {"rtl": [1,0], "ltr": [0,1]}}
            })
        );
    }

    #[test]
    fn normal_response_adds_orders_without_changing_grid_mode() {
        use koma_layout::Maps;
        use ndarray::Array2;
        let mut maps = Maps {
            image: Array2::from_elem((384, 384), 120),
            edge: Array2::zeros((384, 384)),
            center: Array2::ones((384, 384)),
            text: Array2::zeros((384, 384)),
        };
        maps.edge.column_mut(190).fill(1.);
        maps.edge.row_mut(190).fill(1.);
        let page = PreparedPage::from_maps(maps, |_, _| unreachable!()).unwrap();
        let run = |line| {
            let request: Request = serde_json::from_str(line).unwrap();
            request.respond(&page, Instant::now()).unwrap()
        };
        let normal = run(r#"{"image":"page.png"}"#);
        let traced = run(r#"{"image":"page.png","trace":true}"#);
        let grids = run(r#"{"image":"page.png","thresholds":[0.02]}"#);
        assert_eq!(normal["panels"], traced["panels"]);
        assert_eq!(normal["reading_order"], traced["reading_order"]);
        assert_eq!(traced["grid"], grids["grids"][0]);
        assert!(grids.get("reading_order").is_none());
        // Identify corners from the returned geometry, independent of which
        // axis won the first cut.
        let corners = |direction: &str| {
            normal["reading_order"][direction]
                .as_array()
                .unwrap()
                .iter()
                .map(|index| {
                    let panel = &normal["panels"][index.as_u64().unwrap() as usize];
                    let points = panel["points"].as_array().unwrap();
                    let right = points.iter().any(|p| p["x"] == 384);
                    let bottom = points.iter().any(|p| p["y"] == 384);
                    2 * bottom as usize + right as usize
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(corners("ltr"), [0, 1, 2, 3]);
        assert_eq!(corners("rtl"), [1, 0, 3, 2]);
    }

    #[test]
    fn threshold_grid_request_round_trips() {
        let request: Request = serde_json::from_str(
            r#"{"protocol_version":1,"id":7,"image":"page.png","thresholds":[0.02,0.5]}"#,
        )
        .unwrap();
        assert_eq!(request.protocol_version, 1);
        assert_eq!(request.id, 7);
        assert_eq!(request.thresholds, Some(vec![0.02, 0.5]));
    }

    #[test]
    fn response_envelope_contains_protocol_version() {
        let value = response(7, Ok(json!({"panels": []})));
        assert_eq!(value["protocol_version"], PROTOCOL_VERSION);
        assert_eq!(value["id"], 7);
        assert_eq!(value["ok"], true);
        assert_eq!(value["body"]["panels"], json!([]));
    }

    #[test]
    fn unsupported_protocol_version_is_rejected() {
        let request: Request =
            serde_json::from_str(r#"{"protocol_version":2,"id":7,"image":"page.png"}"#).unwrap();
        let error = validate_protocol(&request).unwrap_err().to_string();
        assert!(error.contains("unsupported worker protocol version 2"));
    }

    #[test]
    fn thread_count_must_be_positive() {
        assert_eq!(parse_thread_count("3", "--inference-threads").unwrap(), 3);
        assert!(parse_thread_count("0", "--inference-threads").is_err());
        assert!(parse_thread_count("fast", "--inference-threads").is_err());
    }
}
