//! Local loopback-only `rstml-ssr` dashboard for inspecting `play-probe`
//! campaign artifacts (`manifest.json`, `summary.json`, `traces/*.json`).
//!
//! Strictly read-only, scoped to the selected run root, and never executes
//! commands from the browser.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};

use play_probe_core::{GuidanceDirection, PropertyKind};
use rstml_ssr::{TrustedHtml, html};
use serde_json::Value;

use crate::cli::{
    EpisodeSummary, FaultFilter, GuidanceSummary, Manifest, QueryFilter, SavedTrace, Summary,
    WitnessSummary, format_fault_mask,
};

/// HTTP response produced by [`handle_request`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Response {
    pub status: u16,
    pub content_type: &'static str,
    pub body: String,
}

impl Response {
    fn html(status: u16, body: String) -> Self {
        Self {
            status,
            content_type: "text/html; charset=utf-8",
            body,
        }
    }

    fn json(status: u16, body: String) -> Self {
        Self {
            status,
            content_type: "application/json; charset=utf-8",
            body,
        }
    }

    fn text(status: u16, body: impl Into<String>) -> Self {
        Self {
            status,
            content_type: "text/plain; charset=utf-8",
            body: body.into(),
        }
    }
}

#[derive(Default)]
struct FormFilter {
    has: String,
    without: String,
    outcome: String,
    reason: String,
    faults: String,
}

impl FormFilter {
    fn from_query(query: &str) -> Self {
        let mut filter = Self::default();
        for pair in query.split('&') {
            if pair.is_empty() {
                continue;
            }
            let (raw_k, raw_v) = pair.split_once('=').unwrap_or((pair, ""));
            let key = decode_query_component(raw_k);
            let value = decode_query_component(raw_v).trim().to_owned();
            match key.as_str() {
                "has" => filter.has = value,
                "without" => filter.without = value,
                "outcome" => filter.outcome = value,
                "reason" => filter.reason = value,
                "faults" => filter.faults = value,
                _ => {}
            }
        }
        filter
    }

    fn is_active(&self) -> bool {
        !self.has.is_empty()
            || !self.without.is_empty()
            || !self.outcome.is_empty()
            || !self.reason.is_empty()
            || (!self.faults.is_empty() && !self.faults.eq_ignore_ascii_case("any"))
    }

    fn to_query_filter(&self) -> QueryFilter {
        let faults = match self.faults.to_ascii_lowercase().as_str() {
            "none" => FaultFilter::None,
            "active" => FaultFilter::Active,
            _ => FaultFilter::Any,
        };
        QueryFilter {
            has: (!self.has.is_empty()).then(|| self.has.clone()),
            without: (!self.without.is_empty()).then(|| self.without.clone()),
            outcome: (!self.outcome.is_empty()).then(|| self.outcome.clone()),
            reason: (!self.reason.is_empty()).then(|| self.reason.clone()),
            faults,
        }
    }
}

fn decode_query_component(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                    out.push((hi << 4) | lo);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            byte => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn encode_query_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{:02X}", byte));
        }
    }
    out
}

fn hex_val(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Bind to `127.0.0.1:<port>` and serve campaign artifacts under `root`
/// (with an optional `baseline` run directory for matched-seed A/B diffs).
pub fn serve(root: &Path, baseline: Option<&Path>, port: u16) -> std::io::Result<()> {
    let canonical_root = fs::canonicalize(root)?;
    let canonical_baseline = baseline.map(fs::canonicalize).transpose()?;
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    let listener = TcpListener::bind(addr)?;
    println!(
        "play-probe dashboard listening on http://{addr} (root: {})",
        canonical_root.display()
    );

    for stream in listener.incoming().flatten() {
        let _ = handle_connection(stream, &canonical_root, canonical_baseline.as_deref());
    }
    Ok(())
}

fn handle_connection(
    mut stream: TcpStream,
    root: &Path,
    baseline: Option<&Path>,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("/");

    let resp = if method != "GET" {
        Response::text(405, "Method Not Allowed")
    } else {
        handle_request_with_baseline(root, baseline, target)
    };

    let reason = match resp.status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "Internal Server Error",
    };
    write!(
        stream,
        "HTTP/1.1 {} {reason}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        resp.status,
        resp.content_type,
        resp.body.len(),
        resp.body
    )?;
    stream.flush()
}

/// Pure request router (testable without opening a socket).
pub fn handle_request(root: &Path, target: &str) -> Response {
    handle_request_with_baseline(root, None, target)
}

/// Pure request router with an optional baseline run directory for A/B diffs.
pub fn handle_request_with_baseline(
    root: &Path,
    baseline: Option<&Path>,
    target: &str,
) -> Response {
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    if path == "/" {
        let filter = FormFilter::from_query(query);
        return render_overview(root, baseline, &filter);
    }
    if let Some(file) = path.strip_prefix("/trace/") {
        return render_trace(root, file);
    }
    if let Some(file) = path.strip_prefix("/raw/") {
        return serve_raw_trace(root, file);
    }
    Response::text(404, "Not Found")
}

fn resolve_trace_path(root: &Path, filename: &str) -> Result<PathBuf, Response> {
    if filename.is_empty() || !filename.ends_with(".json") {
        return Err(Response::text(400, "Invalid trace filename"));
    }
    let rel = Path::new(filename);
    let mut comps = rel.components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => {}
        _ => return Err(Response::text(403, "Path traversal rejected")),
    }
    let candidate = root.join("traces").join(rel);
    let canonical_root =
        fs::canonicalize(root).map_err(|_| Response::text(404, "Root not found"))?;
    let canonical_file =
        fs::canonicalize(&candidate).map_err(|_| Response::text(404, "Trace not found"))?;
    if !canonical_file.starts_with(&canonical_root) {
        return Err(Response::text(403, "Path outside run root"));
    }
    Ok(canonical_file)
}

fn trace_href(trace_file: &str) -> String {
    let file_name = Path::new(trace_file)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(trace_file);
    format!("/trace/{file_name}")
}

fn render_overview(root: &Path, baseline_dir: Option<&Path>, filter: &FormFilter) -> Response {
    let manifest: Manifest = match fs::read_to_string(root.join("manifest.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
    {
        Some(m) => m,
        None => return Response::text(404, "manifest.json not found in run root"),
    };
    let summary: Summary = match fs::read_to_string(root.join("summary.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
    {
        Some(s) => s,
        None => return Response::text(404, "summary.json not found in run root"),
    };
    let baseline: Option<Summary> = baseline_dir.and_then(|dir| {
        fs::read_to_string(dir.join("summary.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
    });

    let status_label = if summary.passed { "PASS" } else { "FAIL" };
    let badge_class = if summary.passed {
        "badge badge-pass"
    } else {
        "badge badge-fail"
    };
    let mode_label = if !summary.mode.is_empty() {
        summary.mode.clone()
    } else if !manifest.mode.is_empty() {
        manifest.mode.clone()
    } else {
        "run".to_owned()
    };
    let root_display = root.display().to_string();
    let score_summary = format!(
        "min {:.2} · mean {:.2} · max {:.2}",
        summary.score_min, summary.score_mean, summary.score_max
    );

    let witness_by_marker: BTreeMap<&str, &WitnessSummary> = summary
        .witnesses
        .iter()
        .map(|w| (w.marker.as_str(), w))
        .collect();
    let guidance_by_name: BTreeMap<&str, &GuidanceSummary> = summary
        .guidance
        .iter()
        .map(|g| (g.name.as_str(), g))
        .collect();

    // 1. Properties table (always + sometimes, with witness and near-miss links)
    let prop_rows: Vec<_> = summary
        .properties
        .iter()
        .map(|p| {
            let kind = match p.kind {
                PropertyKind::Always => "always",
                PropertyKind::Sometimes => "sometimes",
            };
            let (st_label, st_class) = if p.satisfied {
                ("PASS", "badge badge-pass")
            } else if p.kind == PropertyKind::Sometimes {
                ("UNHIT", "badge badge-warn")
            } else {
                ("FAIL", "badge badge-fail")
            };
            let coverage = format!("{}/{} runs", p.seeds_hit, summary.episodes_run);
            let checks = format!("{} pass / {} fail", p.passed_count, p.failed_count);
            let witness_cell = if let Some(w) = witness_by_marker.get(p.name.as_str()) {
                let href = trace_href(&w.trace_file);
                let label = if w.fault_mask != 0 || !w.fault_schedule.is_empty() {
                    let eff = w
                        .fault_schedule
                        .iter()
                        .fold(w.fault_mask, |acc, c| acc | c.fault_mask);
                    format!(
                        "seed {} @ step {} (faults {})",
                        w.seed,
                        w.step,
                        format_fault_mask(eff, &summary.faults)
                    )
                } else {
                    format!("seed {} @ step {}", w.seed, w.step)
                };
                html! { <a href={href}>{label}</a> }
            } else if p.kind == PropertyKind::Sometimes
                && !p.satisfied
                && let Some(g) = guidance_by_name.get(p.name.as_str())
            {
                let progress = match g.target {
                    Some(t) => format!("near-miss {:.2}/{:.2}", g.best, t),
                    None => format!("near-miss {:.2}", g.best),
                };
                match (&g.trace_file, g.best_seed, g.best_step) {
                    (Some(tf), Some(seed), Some(step)) => {
                        let href = trace_href(tf);
                        let label = format!("seed {seed} @ step {step}");
                        html! { <span>{progress} " (" <a href={href}>{label}</a> ")"</span> }
                    }
                    (None, Some(seed), Some(step)) => {
                        let label = format!("{progress} (seed {seed} @ step {step})");
                        html! { {label} }
                    }
                    _ => html! { {progress} },
                }
            } else {
                html! { "—" }
            };
            html! {
                <tr>
                    <td><span class={st_class}>{st_label}</span></td>
                    <td><code>{kind}</code></td>
                    <td><code>{&p.name}</code></td>
                    <td>{coverage}</td>
                    <td>{checks}</td>
                    <td>{witness_cell}</td>
                </tr>
            }
        })
        .collect();

    // 2. Exploration archive frontier (when run via `explore`)
    let exploration_section = summary.exploration.as_ref().map(|exp| {
        let total_sim = exp.total_steps + exp.replayed_steps;
        let replay_pct = if total_sim > 0 {
            (exp.replayed_steps as f64) * 100.0 / (total_sim as f64)
        } else {
            0.0
        };
        let mut stats_line = format!(
            "{} waves · {} branches · {} cells · {} new steps · {} replayed ({:.1}%) · {} snapshot restores · {}ms",
            exp.waves_run,
            exp.branches_run,
            exp.cells_discovered,
            exp.total_steps,
            exp.replayed_steps,
            replay_pct,
            exp.snapshot_restores,
            exp.elapsed_ms
        );
        if exp.lookahead_probes > 0 {
            stats_line.push_str(&format!(" · {} lookahead probes", exp.lookahead_probes));
        }
        if exp.nemesis_injections > 0 {
            stats_line.push_str(&format!(" · {} nemesis faults", exp.nemesis_injections));
        }
        if exp.corpus_traces > 0 {
            stats_line.push_str(&format!(
                " · corpus: {} traces ({} cells seeded, {} truncated)",
                exp.corpus_traces, exp.corpus_cells_seeded, exp.corpus_truncated
            ));
        }
        let rows: Vec<_> = exp
            .frontier
            .iter()
            .take(16)
            .map(|cell| {
                let score_str = format!("{:.2}", cell.score);
                let eff = cell
                    .fault_schedule
                    .iter()
                    .fold(cell.fault_mask, |acc, c| acc | c.fault_mask);
                let faults_str = format_fault_mask(eff, &summary.faults);
                let progress_str = if cell.selections > 0 {
                    let pct = (cell.discoveries as f64) * 100.0 / (cell.selections as f64);
                    format!("{}/{} ({:.0}%)", cell.discoveries, cell.selections, pct)
                } else {
                    "0/0 (frontier)".to_owned()
                };
                let reached_str = if cell.reached.is_empty() {
                    "—".to_owned()
                } else {
                    cell.reached.join(", ")
                };
                let trace_cell = if let Some(ref tf) = cell.trace_file {
                    let href = trace_href(tf);
                    html! { <a href={href}>"Inspect"</a> }
                } else {
                    html! { "—" }
                };
                html! {
                    <tr>
                        <td><code>{&cell.cell_id}</code></td>
                        <td>{cell.seed}</td>
                        <td><code>{faults_str}</code></td>
                        <td>{cell.step}</td>
                        <td>{score_str}</td>
                        <td>{cell.visits}</td>
                        <td>{progress_str}</td>
                        <td>{cell.failures_from_here}</td>
                        <td><code>{reached_str}</code></td>
                        <td>{trace_cell}</td>
                    </tr>
                }
            })
            .collect();
        let strategy_table = (!exp.strategy_stats.is_empty()).then(|| {
            let srows: Vec<_> = exp
                .strategy_stats
                .iter()
                .map(|arm| {
                    let avg_reward = if arm.pulls > 0 {
                        format!("{:.2}", arm.reward_sum / (arm.pulls as f64))
                    } else {
                        "0.00".to_owned()
                    };
                    html! {
                        <tr>
                            <td><code>{&arm.name}</code></td>
                            <td>{arm.pulls}</td>
                            <td>{arm.discoveries}</td>
                            <td>{arm.milestones}</td>
                            <td>{arm.guidance_gains}</td>
                            <td>{arm.failures}</td>
                            <td><code>{avg_reward}</code></td>
                        </tr>
                    }
                })
                .collect();
            html! {
                <div>
                    <h3>"Adaptive Strategy Portfolio (UCB1)"</h3>
                    <table>
                        <thead>
                            <tr>
                                <th>"Strategy Arm"</th>
                                <th>"Pulls"</th>
                                <th>"New Cells"</th>
                                <th>"Milestones"</th>
                                <th>"Guidance Peaks"</th>
                                <th>"Failures"</th>
                                <th>"Mean Reward"</th>
                            </tr>
                        </thead>
                        <tbody>{srows}</tbody>
                    </table>
                </div>
            }
        });
        html! {
            <section>
                <h2>"Exploration Archive & Frontier"</h2>
                <p class="summary"><code>{stats_line}</code></p>
                {strategy_table}
                <table>
                    <thead>
                        <tr>
                            <th>"Cell"</th>
                            <th>"Seed"</th>
                            <th>"Faults"</th>
                            <th>"Step"</th>
                            <th>"Score"</th>
                            <th>"Visits"</th>
                            <th>"Progress (new/sel)"</th>
                            <th>"Fail Branches"</th>
                            <th>"Reached"</th>
                            <th>"Witness"</th>
                        </tr>
                    </thead>
                    <tbody>{rows}</tbody>
                </table>
            </section>
        }
    });

    // 3. Numeric & Boolean Guidance / Safety Margins
    let guidance_section = (!summary.guidance.is_empty()).then(|| {
        let rows: Vec<_> = summary
            .guidance
            .iter()
            .map(|g| {
                let dir_label = match g.direction {
                    GuidanceDirection::Maximize => "maximize",
                    GuidanceDirection::Minimize => "minimize",
                };
                let best_str = format!("{:.2}", g.best);
                let target_str = g
                    .target
                    .map_or_else(|| "—".to_owned(), |t| format!("{t:.2}"));
                let margin_str = g
                    .margin
                    .map_or_else(|| "—".to_owned(), |m| format!("{m:+.2}"));
                let coverage = if summary.episodes_run > 0 {
                    format!("{}/{}", g.runs_hit, summary.episodes_run)
                } else {
                    "0/0".to_owned()
                };
                let witness_cell = match (&g.trace_file, g.best_seed, g.best_step) {
                    (Some(tf), Some(seed), Some(step)) => {
                        let href = trace_href(tf);
                        let label = if g.best_fault_mask != 0 {
                            format!(
                                "seed {seed} @ step {step} (faults {})",
                                format_fault_mask(g.best_fault_mask, &summary.faults)
                            )
                        } else {
                            format!("seed {seed} @ step {step}")
                        };
                        html! { <a href={href}>{label}</a> }
                    }
                    (None, Some(seed), Some(step)) => {
                        let label = if g.best_fault_mask != 0 {
                            format!(
                                "seed {seed} @ step {step} (faults {})",
                                format_fault_mask(g.best_fault_mask, &summary.faults)
                            )
                        } else {
                            format!("seed {seed} @ step {step}")
                        };
                        html! { {label} }
                    }
                    _ => html! { "—" },
                };
                html! {
                    <tr>
                        <td><code>{dir_label}</code></td>
                        <td><code>{&g.name}</code></td>
                        <td><code>{best_str}</code></td>
                        <td><code>{target_str}</code></td>
                        <td><code>{margin_str}</code></td>
                        <td>{coverage}</td>
                        <td>{g.samples}</td>
                        <td>{witness_cell}</td>
                    </tr>
                }
            })
            .collect();
        html! {
            <section>
                <h2>"Numeric Guidance & Safety Margins"</h2>
                <table>
                    <thead>
                        <tr>
                            <th>"Direction"</th>
                            <th>"Signal"</th>
                            <th>"Best"</th>
                            <th>"Target / Limit"</th>
                            <th>"Margin"</th>
                            <th>"Runs"</th>
                            <th>"Samples"</th>
                            <th>"Peak Witness"</th>
                        </tr>
                    </thead>
                    <tbody>{rows}</tbody>
                </table>
            </section>
        }
    });

    // 4. Diagnostic observability events (non-failing telemetry)
    let events_section = (!summary.events.is_empty()).then(|| {
        let rows: Vec<_> = summary
            .events
            .iter()
            .map(|ev| {
                let coverage = if summary.episodes_run > 0 {
                    let pct = (ev.runs_hit as f64) * 100.0 / (summary.episodes_run as f64);
                    format!("{}/{} ({:.1}%)", ev.runs_hit, summary.episodes_run, pct)
                } else {
                    "0/0 (0.0%)".to_owned()
                };
                let step_span = format!("{}..={}", ev.first_step, ev.last_step);
                let href = format!("/?has={}", encode_query_component(&ev.name));
                html! {
                    <tr>
                        <td><code>{&ev.name}</code></td>
                        <td>{coverage}</td>
                        <td>{ev.count}</td>
                        <td><code>{step_span}</code></td>
                        <td><a href={href}>"Filter runs"</a></td>
                    </tr>
                }
            })
            .collect();
        html! {
            <section>
                <h2>"Observability Events (non-failing)"</h2>
                <table>
                    <thead>
                        <tr>
                            <th>"Event"</th>
                            <th>"Run Coverage"</th>
                            <th>"Total Hits"</th>
                            <th>"Step Span"</th>
                            <th>"Query"</th>
                        </tr>
                    </thead>
                    <tbody>{rows}</tbody>
                </table>
            </section>
        }
    });

    // 4. Automatic Failure-Cause Correlation Clues
    let correlations_section = (!summary.correlations.is_empty()).then(|| {
        let blocks: Vec<_> = summary
            .correlations
            .iter()
            .map(|corr| {
                let headline = format!(
                    "{}/{} failing runs · fault-free {} · fault-injected {}",
                    corr.failing_runs,
                    corr.total_runs,
                    corr.fault_free_failures,
                    corr.fault_injected_failures
                );
                let clue_rows: Vec<_> = corr
                    .clues
                    .iter()
                    .map(|c| {
                        let recall_str = format!("{:.0}%", c.recall * 100.0);
                        let lift_str = format!("{:.2}x", c.lift);
                        let fail_without_tag = format!(
                            "/?has={}&without={}",
                            encode_query_component(&corr.failure),
                            encode_query_component(&c.tag)
                        );
                        let tag_without_fail = format!(
                            "/?has={}&without={}",
                            encode_query_component(&c.tag),
                            encode_query_component(&corr.failure)
                        );
                        html! {
                            <tr>
                                <td><code>{&c.tag}</code></td>
                                <td>{recall_str}</td>
                                <td><code>{lift_str}</code></td>
                                <td>{c.both}</td>
                                <td><a href={fail_without_tag}>{c.failure_only}</a></td>
                                <td><a href={tag_without_fail}>{c.tag_only}</a></td>
                            </tr>
                        }
                    })
                    .collect();
                html! {
                    <div class="corr-block">
                        <h3>"Failure: " <code>{&corr.failure}</code> " " <span class="meta">{headline}</span></h3>
                        <table>
                            <thead>
                                <tr>
                                    <th>"Correlated Tag"</th>
                                    <th>"Recall P(tag|fail)"</th>
                                    <th>"Lift"</th>
                                    <th>"Both"</th>
                                    <th>"Fail without tag"</th>
                                    <th>"Tag without fail"</th>
                                </tr>
                            </thead>
                            <tbody>{clue_rows}</tbody>
                        </table>
                    </div>
                }
            })
            .collect();
        html! {
            <section>
                <h2>"Failure-Cause Correlation Clues"</h2>
                {blocks}
            </section>
        }
    });

    // 5. Action coverage table
    let total_actions: usize = summary.action_counts.iter().map(|(_, c)| *c).sum();
    let action_rows: Vec<_> = summary
        .action_counts
        .iter()
        .take(15)
        .map(|(name, count)| {
            let pct = if total_actions > 0 {
                format!("{:.1}%", (*count as f64) * 100.0 / (total_actions as f64))
            } else {
                "0.0%".to_owned()
            };
            let seeds_hit = summary.action_seed_counts.get(name).copied().unwrap_or(0);
            let seed_pct = if summary.episodes_run > 0 {
                format!(
                    "{seeds_hit}/{} ({:.1}%)",
                    summary.episodes_run,
                    (seeds_hit as f64) * 100.0 / (summary.episodes_run as f64)
                )
            } else {
                "0/0 (0.0%)".to_owned()
            };
            html! {
                <tr>
                    <td><code>{name}</code></td>
                    <td>{*count}</td>
                    <td>{pct}</td>
                    <td>{seed_pct}</td>
                </tr>
            }
        })
        .collect();

    // 6. Matched-seed + Property/Event/Archive A/B diff section (when --baseline is provided)
    let ab_section = baseline.map(|base| render_ab_section(&base, &summary));

    // 7. Pre-observability filtered episode table
    let query_filter = filter.to_query_filter();
    let matched_episodes: Vec<&EpisodeSummary> = summary
        .episodes
        .iter()
        .filter(|ep| query_filter.matches_with_faults(ep, &summary.faults))
        .collect();
    let match_pct = if !summary.episodes.is_empty() {
        (matched_episodes.len() as f64) * 100.0 / (summary.episodes.len() as f64)
    } else {
        0.0
    };
    let match_summary = format!(
        "Showing {} of {} matching runs ({:.1}% of {} total)",
        matched_episodes.len().min(32),
        matched_episodes.len(),
        match_pct,
        summary.episodes.len()
    );
    let ep_rows: Vec<_> = matched_episodes
        .iter()
        .take(32)
        .map(|ep| {
            let outcome = format!("{:?}", ep.outcome);
            let faults_str = format_fault_mask(ep.effective_fault_mask(), &summary.faults);
            let reason = ep.reason.as_deref().unwrap_or("—").to_owned();
            let score = format!("{:.2}", ep.score);
            let reached = if !ep.first_hits.is_empty() {
                ep.first_hits
                    .iter()
                    .map(|(k, step)| format!("{k}@{step}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            } else if ep.reached.is_empty() {
                "—".to_owned()
            } else {
                ep.reached.join(", ")
            };
            let events = if ep.events.is_empty() {
                "—".to_owned()
            } else {
                ep.events
                    .iter()
                    .map(|(k, step)| format!("{k}@{step}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let metrics = if ep.metrics.is_empty() {
                "—".to_owned()
            } else {
                ep.metrics
                    .iter()
                    .map(|(k, v)| format!("{k}={v:.2}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            html! {
                <tr>
                    <td>{ep.seed}</td>
                    <td><code>{faults_str}</code></td>
                    <td><code>{outcome}</code></td>
                    <td><code>{reason}</code></td>
                    <td>{ep.steps}</td>
                    <td>{score}</td>
                    <td><code>{reached}</code></td>
                    <td><code>{events}</code></td>
                    <td><code>{metrics}</code></td>
                </tr>
            }
        })
        .collect();

    let reset_link = filter
        .is_active()
        .then(|| html! { <a href="/">"Reset"</a> });

    let findings_section = if summary.findings.is_empty() {
        html! { <p>"No failing `always` assertions in this campaign."</p> }
    } else {
        let rows: Vec<_> = summary
            .findings
            .iter()
            .map(|f| {
                let replay_cmd = format!("play-probe replay {}/{}", root_display, f.trace_file);
                let href = trace_href(&f.trace_file);
                let assertions_text = f.failed_assertions.join(", ");
                let eff_faults = f
                    .fault_schedule
                    .iter()
                    .fold(f.fault_mask, |acc, c| acc | c.fault_mask);
                let faults_str = format_fault_mask(eff_faults, &summary.faults);
                let hits_str = format!("{} runs / {} seeds", f.occurrences, f.affected_seeds);
                let min_cell = match (f.minimized_steps, f.minimized_trace_file.as_deref()) {
                    (Some(steps), Some(tf)) => {
                        let min_href = trace_href(tf);
                        let mut parts = vec![format!("{steps} steps")];
                        if let Some(min_fm) = f.minimized_fault_mask {
                            parts.push(format!(
                                "faults {}",
                                format_fault_mask(min_fm, &summary.faults)
                            ));
                        }
                        if let Some(simp) = f.simplified_actions {
                            parts.push(format!("{simp} simplified"));
                        }
                        let label = parts.join(", ");
                        html! { <a href={min_href}>{label}</a> }
                    }
                    _ => html! { "—" },
                };
                let blame_text = match &f.blame {
                    Some(b) => match b.critical_step {
                        Some(step) => {
                            let lead = b.failing_step.saturating_sub(step + 1);
                            format!(
                                "step {step} (-{lead}): {} vs {} ({}/{})",
                                b.recorded_action.as_deref().unwrap_or("?"),
                                b.safe_alternative.as_deref().unwrap_or("?"),
                                b.safe_alternatives_count,
                                b.total_legal_actions
                            )
                        }
                        None => format!("unavoidable (scanned {})", b.steps_scanned),
                    },
                    None => "—".to_owned(),
                };
                html! {
                    <tr>
                        <td><code>{assertions_text}</code></td>
                        <td>{hits_str}</td>
                        <td>{f.seed}</td>
                        <td><code>{faults_str}</code></td>
                        <td>{f.first_failing_step}</td>
                        <td>{min_cell}</td>
                        <td><code>{blame_text}</code></td>
                        <td><code>{replay_cmd}</code></td>
                        <td><a href={href}>"Inspect"</a></td>
                    </tr>
                }
            })
            .collect();
        html! {
            <table>
                <thead>
                    <tr>
                        <th>"Failed Assertions"</th>
                        <th>"Hits"</th>
                        <th>"Seed"</th>
                        <th>"Faults"</th>
                        <th>"Step"</th>
                        <th>"Minimized"</th>
                        <th>"Blame (Point of No Return)"</th>
                        <th>"Replay Command"</th>
                        <th>"Trace"</th>
                    </tr>
                </thead>
                <tbody>{rows}</tbody>
            </table>
        }
    };

    let rendered = html! {
        <!DOCTYPE html>
        <html lang="en">
            <head>
                <meta charset="utf-8" />
                <title>"play-probe — " {&manifest.game_name}</title>
                <style>{TrustedHtml(BASE_CSS)}</style>
            </head>
            <body>
                <header>
                    <h1>"play-probe: " {&manifest.game_name}</h1>
                    <p class="meta">
                        "mode: " <code>{mode_label}</code>
                        " · v" {&manifest.game_version}
                        " · adapter v" {&manifest.adapter_version}
                        " · seeds " {manifest.seed_start} ".." {manifest.seed_start + manifest.seed_count}
                        " · max steps " {manifest.max_steps_per_episode}
                    </p>
                </header>
                <section class="summary">
                    <span class={badge_class}>{status_label}</span>
                    <span>"Runs: " {summary.episodes_run}</span>
                    <span>"Win: " {summary.wins}</span>
                    <span>"Loss: " {summary.losses}</span>
                    <span>"Timeout: " {summary.timed_out_episodes}</span>
                    <span>"Score: " {score_summary}</span>
                </section>
                {ab_section}
                {exploration_section}
                <section>
                    <h2>"Properties (always / sometimes)"</h2>
                    <table>
                        <thead>
                            <tr>
                                <th>"Status"</th>
                                <th>"Kind"</th>
                                <th>"Property"</th>
                                <th>"Coverage"</th>
                                <th>"Checks"</th>
                                <th>"Shortest Witness"</th>
                            </tr>
                        </thead>
                        <tbody>{prop_rows}</tbody>
                    </table>
                </section>
                {guidance_section}
                {events_section}
                <section>
                    <h2>"Findings"</h2>
                    {findings_section}
                </section>
                {correlations_section}
                <section>
                    <h2>"Action Coverage (" {total_actions} " total)"</h2>
                    <table>
                        <thead>
                            <tr>
                                <th>"Action"</th>
                                <th>"Count"</th>
                                <th>"Action Share"</th>
                                <th>"Run Share"</th>
                            </tr>
                        </thead>
                        <tbody>{action_rows}</tbody>
                    </table>
                </section>
                <section>
                    <h2>"Pre-Observability Episode Query"</h2>
                    <form method="GET" action="/" class="query-form">
                        <label>"Has " <input type="text" name="has" value={&filter.has} placeholder="marker, event, fault:bit_0" /></label>
                        <label>"Without " <input type="text" name="without" value={&filter.without} placeholder="marker or failure" /></label>
                        <label>"Outcome " <input type="text" name="outcome" value={&filter.outcome} placeholder="Win / Loss / Timeout" /></label>
                        <label>"Reason " <input type="text" name="reason" value={&filter.reason} placeholder="substring" /></label>
                        <label>"Faults " <input type="text" name="faults" value={&filter.faults} placeholder="any / none / active" /></label>
                        <button type="submit">"Filter"</button>
                        {reset_link}
                    </form>
                    <p class="meta">{match_summary}</p>
                    <table>
                        <thead>
                            <tr>
                                <th>"Seed"</th>
                                <th>"Faults"</th>
                                <th>"Outcome"</th>
                                <th>"Reason"</th>
                                <th>"Steps"</th>
                                <th>"Score"</th>
                                <th>"Reached (@step)"</th>
                                <th>"Events (@step)"</th>
                                <th>"Metrics"</th>
                            </tr>
                        </thead>
                        <tbody>{ep_rows}</tbody>
                    </table>
                </section>
            </body>
        </html>
    };

    match rendered {
        Ok(markup) => Response::html(200, markup.into_string()),
        Err(err) => Response::text(500, format!("render error: {err}")),
    }
}

fn render_ab_section(base: &Summary, cur: &Summary) -> rstml_ssr::RenderResult<rstml_ssr::Markup> {
    let base_scores: BTreeMap<u64, f64> = base.episodes.iter().map(|e| (e.seed, e.score)).collect();
    let mut matched = 0_usize;
    let mut sum_a = 0.0;
    let mut sum_b = 0.0;
    let mut b_wins = 0_usize;
    let mut a_wins = 0_usize;
    let mut ties = 0_usize;
    for ep in &cur.episodes {
        if let Some(&sa) = base_scores.get(&ep.seed) {
            matched += 1;
            sum_a += sa;
            sum_b += ep.score;
            let d = ep.score - sa;
            if d > f64::EPSILON {
                b_wins += 1;
            } else if d < -f64::EPSILON {
                a_wins += 1;
            } else {
                ties += 1;
            }
        }
    }
    let (ma, mb, delta) = if matched > 0 {
        let n = matched as f64;
        (sum_a / n, sum_b / n, (sum_b - sum_a) / n)
    } else {
        (0.0, 0.0, 0.0)
    };
    let mut headline = format!(
        "{matched} matched seeds · mean {delta:+.2} ({ma:.2} -> {mb:.2}) · W/L/T {b_wins}/{a_wins}/{ties}"
    );
    if let (Some(be), Some(ce)) = (&base.exploration, &cur.exploration) {
        headline.push_str(&format!(
            " · archive cells {} -> {}",
            be.cells_discovered, ce.cells_discovered
        ));
    }

    let base_props: BTreeMap<&str, (PropertyKind, bool, f64)> = base
        .properties
        .iter()
        .map(|p| {
            let pct = if base.episodes_run > 0 {
                (p.seeds_hit as f64) * 100.0 / (base.episodes_run as f64)
            } else {
                0.0
            };
            (p.name.as_str(), (p.kind, p.satisfied, pct))
        })
        .collect();
    let cur_props: BTreeMap<&str, (PropertyKind, bool, f64)> = cur
        .properties
        .iter()
        .map(|p| {
            let pct = if cur.episodes_run > 0 {
                (p.seeds_hit as f64) * 100.0 / (cur.episodes_run as f64)
            } else {
                0.0
            };
            (p.name.as_str(), (p.kind, p.satisfied, pct))
        })
        .collect();

    let all_prop_names: BTreeSet<&str> =
        base_props.keys().chain(cur_props.keys()).copied().collect();

    let mut diff_rows = Vec::new();
    for name in all_prop_names {
        let b = base_props.get(name).copied();
        let c = cur_props.get(name).copied();
        let (kind_str, status_change, rate_change) = match (b, c) {
            (Some((k, bs, bp)), Some((_, cs, cp))) => {
                let ks = match k {
                    PropertyKind::Always => "always",
                    PropertyKind::Sometimes => "sometimes",
                };
                let sc = match (bs, cs) {
                    (true, true) => "PASS -> PASS",
                    (false, false) => "FAIL -> FAIL",
                    (true, false) => "REGRESSED (PASS -> FAIL)",
                    (false, true) => "IMPROVED (FAIL -> PASS)",
                };
                (ks, sc, format!("{bp:.1}% -> {cp:.1}% ({:+.1}%)", cp - bp))
            }
            (None, Some((k, cs, cp))) => {
                let ks = match k {
                    PropertyKind::Always => "always",
                    PropertyKind::Sometimes => "sometimes",
                };
                let sc = if cs { "NEW (PASS)" } else { "NEW (FAIL)" };
                (ks, sc, format!("— -> {cp:.1}%"))
            }
            (Some((k, _, bp)), None) => {
                let ks = match k {
                    PropertyKind::Always => "always",
                    PropertyKind::Sometimes => "sometimes",
                };
                (ks, "REMOVED", format!("{bp:.1}% -> —"))
            }
            (None, None) => continue,
        };
        diff_rows.push(html! {
            <tr>
                <td><code>{kind_str}</code></td>
                <td><code>{name}</code></td>
                <td><code>{status_change}</code></td>
                <td><code>{rate_change}</code></td>
            </tr>
        });
    }

    let base_guidance: BTreeMap<&str, (GuidanceDirection, f64, Option<f64>)> = base
        .guidance
        .iter()
        .map(|g| (g.name.as_str(), (g.direction, g.best, g.target)))
        .collect();
    let cur_guidance: BTreeMap<&str, (GuidanceDirection, f64, Option<f64>)> = cur
        .guidance
        .iter()
        .map(|g| (g.name.as_str(), (g.direction, g.best, g.target)))
        .collect();
    let all_guidance_names: BTreeSet<&str> = base_guidance
        .keys()
        .chain(cur_guidance.keys())
        .copied()
        .collect();
    for name in all_guidance_names {
        let b = base_guidance.get(name).copied();
        let c = cur_guidance.get(name).copied();
        let (kind_str, status_change, shift) = match (b, c) {
            (Some((_, bb, _)), Some((dir, cb, tgt))) => {
                let ks = match dir {
                    GuidanceDirection::Maximize => "guidance (max)",
                    GuidanceDirection::Minimize => "guidance (min)",
                };
                let gain = dir.improvement(bb, cb);
                let sc = if gain > f64::EPSILON {
                    "IMPROVED"
                } else if gain < -f64::EPSILON {
                    "REGRESSED"
                } else {
                    "UNCHANGED"
                };
                let suffix = tgt.map_or_else(String::new, |t| format!(" [target {t:.2}]"));
                (ks, sc, format!("{bb:.2} -> {cb:.2} ({gain:+.2}){suffix}"))
            }
            (None, Some((dir, cb, tgt))) => {
                let ks = match dir {
                    GuidanceDirection::Maximize => "guidance (max)",
                    GuidanceDirection::Minimize => "guidance (min)",
                };
                let suffix = tgt.map_or_else(String::new, |t| format!(" [target {t:.2}]"));
                (ks, "NEW", format!("— -> {cb:.2}{suffix}"))
            }
            (Some((dir, bb, _)), None) => {
                let ks = match dir {
                    GuidanceDirection::Maximize => "guidance (max)",
                    GuidanceDirection::Minimize => "guidance (min)",
                };
                (ks, "REMOVED", format!("{bb:.2} -> —"))
            }
            (None, None) => continue,
        };
        diff_rows.push(html! {
            <tr>
                <td><code>{kind_str}</code></td>
                <td><code>{name}</code></td>
                <td><code>{status_change}</code></td>
                <td><code>{shift}</code></td>
            </tr>
        });
    }

    let base_events: BTreeMap<&str, f64> = base
        .events
        .iter()
        .map(|ev| {
            let pct = if base.episodes_run > 0 {
                (ev.runs_hit as f64) * 100.0 / (base.episodes_run as f64)
            } else {
                0.0
            };
            (ev.name.as_str(), pct)
        })
        .collect();
    let cur_events: BTreeMap<&str, f64> = cur
        .events
        .iter()
        .map(|ev| {
            let pct = if cur.episodes_run > 0 {
                (ev.runs_hit as f64) * 100.0 / (cur.episodes_run as f64)
            } else {
                0.0
            };
            (ev.name.as_str(), pct)
        })
        .collect();
    let all_event_names: BTreeSet<&str> = base_events
        .keys()
        .chain(cur_events.keys())
        .copied()
        .collect();
    for name in all_event_names {
        let bp = base_events.get(name).copied().unwrap_or(0.0);
        let cp = cur_events.get(name).copied().unwrap_or(0.0);
        let rate_change = format!("{bp:.1}% -> {cp:.1}% ({:+.1}%)", cp - bp);
        diff_rows.push(html! {
            <tr>
                <td><code>"event"</code></td>
                <td><code>{name}</code></td>
                <td><code>"TELEMETRY"</code></td>
                <td><code>{rate_change}</code></td>
            </tr>
        });
    }

    let diff_table = (!diff_rows.is_empty()).then(|| {
        html! {
            <table>
                <thead>
                    <tr>
                        <th>"Kind"</th>
                        <th>"Name"</th>
                        <th>"Status"</th>
                        <th>"Coverage Shift"</th>
                    </tr>
                </thead>
                <tbody>{diff_rows}</tbody>
            </table>
        }
    });

    html! {
        <section>
            <h2>"Matched-Seed & Pre-Observability A/B Comparison (vs baseline)"</h2>
            <p class="summary"><code>{headline}</code></p>
            {diff_table}
        </section>
    }
}

fn render_trace(root: &Path, filename: &str) -> Response {
    let path = match resolve_trace_path(root, filename) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(_) => return Response::text(404, "Trace not found"),
    };
    let trace: SavedTrace<Value> = match serde_json::from_str(&raw) {
        Ok(t) => t,
        Err(err) => return Response::text(400, format!("Invalid trace JSON: {err}")),
    };

    let replay_cmd = format!("play-probe replay {}", path.display());
    let inspect_step = trace
        .first_failing_step
        .unwrap_or(trace.actions.len())
        .saturating_sub(1);
    let inspect_cmd = format!("play-probe inspect {} --at {inspect_step}", path.display());
    let raw_href = format!("/raw/{filename}");
    let hash_hex = format!("{:#018x}", trace.final_hash);
    let summary_faults: Vec<crate::cli::FaultInfo> = fs::read_to_string(root.join("summary.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<Summary>(&s).ok())
        .map(|s| s.faults)
        .unwrap_or_default();
    let faults_label = format_fault_mask(trace.fault_mask, &summary_faults);
    let schedule_text = if trace.fault_schedule.is_empty() {
        None
    } else {
        let items: Vec<String> = trace
            .fault_schedule
            .iter()
            .map(|c| {
                format!(
                    "@{} -> {}",
                    c.step,
                    format_fault_mask(c.fault_mask, &summary_faults)
                )
            })
            .collect();
        Some(items.join(", "))
    };
    let step_text = trace
        .first_failing_step
        .map_or_else(|| "none".to_owned(), |s| s.to_string());
    let assertions_text = if trace.failed_assertions.is_empty() {
        "none".to_owned()
    } else {
        trace.failed_assertions.join(", ")
    };

    let action_items: Vec<_> = trace
        .actions
        .iter()
        .map(|action| {
            let label = action.to_string();
            html! { <li><code>{label}</code></li> }
        })
        .collect();

    let rendered = html! {
        <!DOCTYPE html>
        <html lang="en">
            <head>
                <meta charset="utf-8" />
                <title>"Trace seed " {trace.seed} " — " {&trace.game_name}</title>
                <style>{TrustedHtml(BASE_CSS)}</style>
            </head>
            <body>
                <p><a href="/">"← Back to campaign"</a> " · " <a href={raw_href}>"Raw JSON"</a></p>
                <h1>"Trace: seed " {trace.seed}</h1>
                <p class="meta">
                    {&trace.game_name} " v" {&trace.game_version}
                    " · adapter v" {&trace.adapter_version}
                    " · faults: " <code>{faults_label}</code>
                    " · first failing step: " {step_text}
                    " · hash: " <code>{hash_hex}</code>
                </p>
                {schedule_text.map(|s| html! { <p><strong>"Fault schedule: "</strong><code>{s}</code></p> })}
                <p><strong>"Failed assertions: "</strong><code>{assertions_text}</code></p>
                <p><strong>"Reproduce: "</strong><code>{replay_cmd}</code></p>
                <p><strong>"Time-travel inspect: "</strong><code>{inspect_cmd}</code></p>
                <h2>"Actions (" {trace.actions.len()} ")"</h2>
                <ol>{action_items}</ol>
            </body>
        </html>
    };

    match rendered {
        Ok(markup) => Response::html(200, markup.into_string()),
        Err(err) => Response::text(500, format!("render error: {err}")),
    }
}

fn serve_raw_trace(root: &Path, filename: &str) -> Response {
    let path = match resolve_trace_path(root, filename) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    match fs::read_to_string(&path) {
        Ok(raw) => Response::json(200, raw),
        Err(_) => Response::text(404, "Trace not found"),
    }
}

const BASE_CSS: &str = "
body { font-family: system-ui, sans-serif; max-width: 1120px; margin: 2rem auto; padding: 0 1rem; color: #111; line-height: 1.5; }
.meta { color: #555; font-size: 0.9rem; }
.summary { display: flex; flex-wrap: wrap; gap: 1.25rem; align-items: center; padding: 0.75rem 1rem; background: #f4f4f5; border-radius: 6px; margin: 1rem 0; }
.badge { color: #fff; font-weight: 700; padding: 0.2rem 0.6rem; border-radius: 4px; font-size: 0.85rem; }
.badge-pass { background: #15803d; }
.badge-fail { background: #b91c1c; }
.badge-warn { background: #b45309; }
.corr-block { margin: 1rem 0; }
.query-form { display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: center; padding: 0.75rem 1rem; background: #f4f4f5; border-radius: 6px; margin: 0.75rem 0; }
.query-form label { font-size: 0.85rem; color: #333; }
.query-form input { margin-left: 0.25rem; padding: 0.25rem 0.45rem; border: 1px solid #d4d4d8; border-radius: 4px; font-size: 0.85rem; }
.query-form button { padding: 0.3rem 0.75rem; background: #111; color: #fff; border: none; border-radius: 4px; cursor: pointer; font-size: 0.85rem; }
table { width: 100%; border-collapse: collapse; margin-top: 0.75rem; }
th, td { text-align: left; padding: 0.5rem; border-bottom: 1px solid #e4e4e7; font-size: 0.9rem; }
code { background: #f4f4f5; padding: 0.1rem 0.3rem; border-radius: 3px; font-size: 0.85rem; }
a { color: #1d4ed8; }
";
