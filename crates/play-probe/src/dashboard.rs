//! Local loopback-only `rstml-ssr` dashboard for inspecting `play-probe`
//! campaign artifacts (`manifest.json`, `summary.json`, `traces/*.json`).
//!
//! Strictly read-only, scoped to the selected run root, and never executes
//! commands from the browser.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};

use play_probe_core::PropertyKind;
use rstml_ssr::{TrustedHtml, html};
use serde_json::Value;

use crate::cli::{EpisodeSummary, Manifest, SavedTrace, Summary, WitnessSummary};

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
struct EpisodeFilter {
    has: String,
    without: String,
    outcome: String,
    reason: String,
}

impl EpisodeFilter {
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
    }

    fn matches(&self, ep: &EpisodeSummary) -> bool {
        if !self.has.is_empty() && !episode_has_tag(ep, &self.has) {
            return false;
        }
        if !self.without.is_empty() && episode_has_tag(ep, &self.without) {
            return false;
        }
        if !self.outcome.is_empty() {
            let outcome_label = format!("{:?}", ep.outcome);
            if !outcome_label.eq_ignore_ascii_case(&self.outcome) {
                return false;
            }
        }
        if !self.reason.is_empty() {
            let reason = ep.reason.as_deref().unwrap_or("");
            if !reason
                .to_ascii_lowercase()
                .contains(&self.reason.to_ascii_lowercase())
            {
                return false;
            }
        }
        true
    }
}

fn episode_has_tag(ep: &EpisodeSummary, tag: &str) -> bool {
    ep.reached.iter().any(|name| name == tag) || ep.failures.iter().any(|name| name == tag)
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
        let filter = EpisodeFilter::from_query(query);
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

fn render_overview(root: &Path, baseline_dir: Option<&Path>, filter: &EpisodeFilter) -> Response {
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

    // 1. Properties table (always + sometimes, with witness links)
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
                let label = format!("seed {} @ step {}", w.seed, w.step);
                html! { <a href={href}>{label}</a> }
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
        let stats_line = format!(
            "{} waves · {} branches · {} cells · {} new steps · {} replayed ({:.1}%)",
            exp.waves_run,
            exp.branches_run,
            exp.cells_discovered,
            exp.total_steps,
            exp.replayed_steps,
            replay_pct
        );
        let rows: Vec<_> = exp
            .frontier
            .iter()
            .take(16)
            .map(|cell| {
                let score_str = format!("{:.2}", cell.score);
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
        html! {
            <section>
                <h2>"Exploration Archive & Frontier"</h2>
                <p class="summary"><code>{stats_line}</code></p>
                <table>
                    <thead>
                        <tr>
                            <th>"Cell"</th>
                            <th>"Seed"</th>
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

    // 3. Action coverage table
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

    // 4. Matched-seed A/B diff section (when --baseline is provided)
    let ab_section = baseline.map(|base| {
        let base_scores: BTreeMap<u64, f64> =
            base.episodes.iter().map(|e| (e.seed, e.score)).collect();
        let mut matched = 0_usize;
        let mut sum_a = 0.0;
        let mut sum_b = 0.0;
        let mut b_wins = 0_usize;
        let mut a_wins = 0_usize;
        let mut ties = 0_usize;
        for ep in &summary.episodes {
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
        let line = format!(
            "{matched} matched seeds · mean {delta:+.2} ({ma:.2} -> {mb:.2}) · W/L/T {b_wins}/{a_wins}/{ties}"
        );
        html! {
            <section>
                <h2>"Matched-Seed A/B Comparison (vs baseline)"</h2>
                <p class="summary"><code>{line}</code></p>
            </section>
        }
    });

    // 5. Pre-observability filtered episode table
    let matched_episodes: Vec<&EpisodeSummary> = summary
        .episodes
        .iter()
        .filter(|ep| filter.matches(ep))
        .collect();
    let match_pct = if !summary.episodes.is_empty() {
        (matched_episodes.len() as f64) * 100.0 / (summary.episodes.len() as f64)
    } else {
        0.0
    };
    let match_summary = format!(
        "Showing {} of {} matching episodes ({:.1}% of {} total)",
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
                    <td><code>{outcome}</code></td>
                    <td><code>{reason}</code></td>
                    <td>{ep.steps}</td>
                    <td>{score}</td>
                    <td><code>{reached}</code></td>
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
                html! {
                    <tr>
                        <td>{f.seed}</td>
                        <td>{f.first_failing_step}</td>
                        <td><code>{assertions_text}</code></td>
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
                        <th>"Seed"</th>
                        <th>"First Failing Step"</th>
                        <th>"Failed Assertions"</th>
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
                <section>
                    <h2>"Findings"</h2>
                    {findings_section}
                </section>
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
                        <label>"Has " <input type="text" name="has" value={&filter.has} placeholder="marker or failure" /></label>
                        <label>"Without " <input type="text" name="without" value={&filter.without} placeholder="marker or failure" /></label>
                        <label>"Outcome " <input type="text" name="outcome" value={&filter.outcome} placeholder="Win / Loss / Timeout" /></label>
                        <label>"Reason " <input type="text" name="reason" value={&filter.reason} placeholder="substring" /></label>
                        <button type="submit">"Filter"</button>
                        {reset_link}
                    </form>
                    <p class="meta">{match_summary}</p>
                    <table>
                        <thead>
                            <tr>
                                <th>"Seed"</th>
                                <th>"Outcome"</th>
                                <th>"Reason"</th>
                                <th>"Steps"</th>
                                <th>"Score"</th>
                                <th>"Reached (@step)"</th>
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
                    " · first failing step: " {step_text}
                    " · hash: " <code>{hash_hex}</code>
                </p>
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
body { font-family: system-ui, sans-serif; max-width: 1080px; margin: 2rem auto; padding: 0 1rem; color: #111; line-height: 1.5; }
.meta { color: #555; font-size: 0.9rem; }
.summary { display: flex; flex-wrap: wrap; gap: 1.25rem; align-items: center; padding: 0.75rem 1rem; background: #f4f4f5; border-radius: 6px; margin: 1rem 0; }
.badge { color: #fff; font-weight: 700; padding: 0.2rem 0.6rem; border-radius: 4px; font-size: 0.85rem; }
.badge-pass { background: #15803d; }
.badge-fail { background: #b91c1c; }
.badge-warn { background: #b45309; }
.query-form { display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: center; padding: 0.75rem 1rem; background: #f4f4f5; border-radius: 6px; margin: 0.75rem 0; }
.query-form label { font-size: 0.85rem; color: #333; }
.query-form input { margin-left: 0.25rem; padding: 0.25rem 0.45rem; border: 1px solid #d4d4d8; border-radius: 4px; font-size: 0.85rem; }
.query-form button { padding: 0.3rem 0.75rem; background: #111; color: #fff; border: none; border-radius: 4px; cursor: pointer; font-size: 0.85rem; }
table { width: 100%; border-collapse: collapse; margin-top: 0.75rem; }
th, td { text-align: left; padding: 0.5rem; border-bottom: 1px solid #e4e4e7; font-size: 0.9rem; }
code { background: #f4f4f5; padding: 0.1rem 0.3rem; border-radius: 3px; font-size: 0.85rem; }
a { color: #1d4ed8; }
";
