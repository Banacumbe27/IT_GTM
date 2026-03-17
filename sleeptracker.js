const MODEL_BASE = new URL("./", window.location.href);
		const MODEL_CHECKPOINT = new URL("./sleep_tracker/model.json", MODEL_BASE).toString();
		const MODEL_METADATA = new URL("./sleep_tracker/metadata.json", MODEL_BASE).toString();
		const STORAGE_KEY = "sleep-tracker-simple-v1";

		const THRESHOLD = 0.65;
		const COUGH_COOLDOWN_MS = 1200;
		const SNORE_MIN_DURATION_MS = 1500;
		const SNORE_GAP_MS = 2500;

		const trackBtn = document.getElementById("trackBtn");
		const statusEl = document.getElementById("status");
		const clockEl = document.getElementById("clock");
		const reportEl = document.getElementById("report");
		const trendBarsEl = document.getElementById("trendBars");
		const trendLineEl = document.getElementById("trendLine");
		const trendUnitsEl = document.getElementById("trendUnits");
		const trendTooltipEl = document.getElementById("trendTooltip");

		let recognizer = null;
		let labels = [];
		let coughIndex = -1;
		let snoreIndex = -1;
		let listening = false;
		let session = null;
		let timer = null;

		function setTrackingTheme(active) {
			document.body.classList.toggle("tracking", active);
		}

		function setStatus(text, error = false) {
			statusEl.textContent = text;
			statusEl.style.color = error ? "#b91c1c" : "inherit";
		}

		function toTime(ms) {
			return new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
		}

		function formatSeconds(ms) {
			return Math.max(0, Math.round(ms / 1000));
		}

		function updateClock() {
			if (!session) {
				clockEl.textContent = "";
				return;
			}
			const elapsed = Date.now() - session.startMs;
			const totalMin = Math.floor(elapsed / 60000);
			const h = Math.floor(totalMin / 60);
			const m = totalMin % 60;
			clockEl.textContent = `Tracking ${h}h ${m}m`;
		}

		function resolveIndices() {
			coughIndex = labels.findIndex((x) => x.toLowerCase().includes("cough"));
			snoreIndex = labels.findIndex((x) => x.toLowerCase().includes("snor"));
		}

		async function ensureModel() {
			if (recognizer) return recognizer;
			recognizer = speechCommands.create("BROWSER_FFT", undefined, MODEL_CHECKPOINT, MODEL_METADATA);
			await recognizer.ensureModelLoaded();
			labels = recognizer.wordLabels();
			resolveIndices();
			return recognizer;
		}

		function startSessionState() {
			session = {
				id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
				startMs: Date.now(),
				coughTimes: [],
				snoreEvents: [],
				lastCoughMs: 0,
				activeSnoreStartMs: null,
				lastSnoreSeenMs: 0
			};
		}

		function maybeRecordCough(scores, nowMs) {
			if (coughIndex < 0) return;
			const topIndex = scores.indexOf(Math.max(...scores));
			const isCough = topIndex === coughIndex && scores[coughIndex] >= THRESHOLD;
			if (!isCough) return;
			if (nowMs - session.lastCoughMs < COUGH_COOLDOWN_MS) return;
			session.lastCoughMs = nowMs;
			session.coughTimes.push(nowMs);
		}

		function maybeTrackSnore(scores, nowMs) {
			if (snoreIndex < 0) return;
			const topIndex = scores.indexOf(Math.max(...scores));
			const isSnore = topIndex === snoreIndex && scores[snoreIndex] >= THRESHOLD;

			if (isSnore) {
				session.lastSnoreSeenMs = nowMs;
				if (session.activeSnoreStartMs === null) {
					session.activeSnoreStartMs = nowMs;
				}
				return;
			}

			if (session.activeSnoreStartMs === null) return;
			if (nowMs - session.lastSnoreSeenMs < SNORE_GAP_MS) return;

			const durationMs = session.lastSnoreSeenMs - session.activeSnoreStartMs;
			if (durationMs >= SNORE_MIN_DURATION_MS) {
				session.snoreEvents.push({
					startMs: session.activeSnoreStartMs,
					endMs: session.lastSnoreSeenMs,
					durationMs
				});
			}
			session.activeSnoreStartMs = null;
			session.lastSnoreSeenMs = 0;
		}

		function finalizeOpenSnore(endMs) {
			if (session.activeSnoreStartMs === null) return;
			const finalEnd = Math.max(session.lastSnoreSeenMs, endMs);
			const durationMs = finalEnd - session.activeSnoreStartMs;
			if (durationMs >= SNORE_MIN_DURATION_MS) {
				session.snoreEvents.push({
					startMs: session.activeSnoreStartMs,
					endMs: finalEnd,
					durationMs
				});
			}
			session.activeSnoreStartMs = null;
			session.lastSnoreSeenMs = 0;
		}

		function grade(coughCount, snoreSeconds) {
			if (snoreSeconds > 1500 || coughCount >= 10) {
				return {
					label: "Poor Sleep",
					tone: "poor",
					note: "Frequent disturbance detected. Consider tracking multiple nights and discussing with a clinician if this repeats."
				};
			}
			if (snoreSeconds > 480 || coughCount >= 2) {
				return {
					label: "Watch",
					tone: "watch",
					note: "Some disturbance was detected. Monitor patterns across a few nights."
				};
			}
			return {
				label: "Slept Well",
				tone: "good",
				note: "Low disturbance detected this session."
			};
		}

		function saveReport(report) {
			try {
				const all = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
				all.push(report);
				localStorage.setItem(STORAGE_KEY, JSON.stringify(all));
			} catch {
				// Ignore storage errors and still render report.
			}
		}

		function loadReports() {
			try {
				return JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
			} catch {
				return [];
			}
		}

		function renderTrend() {
			const reports = loadReports();
			if (!reports.length) {
				trendBarsEl.innerHTML = '<div class="muted">No sleep sessions yet.</div>';
				trendLineEl.innerHTML = "";
				trendUnitsEl.textContent = "";
				trendTooltipEl.classList.remove("show");
				return;
			}

			const recent = reports.slice(-7);
			const maxSnore = Math.max(...recent.map((r) => Number(r.snoreSeconds || 0)), 60);
			const maxCough = Math.max(...recent.map((r) => Number(r.coughCount || 0)), 1);
			trendBarsEl.innerHTML = recent.map((r) => {
				const snore = Number(r.snoreSeconds || 0);
				const pct = Math.max(8, (snore / maxSnore) * 100);
				const d = new Date(r.createdAt || Date.now());
				const label = d.toLocaleDateString([], { month: "numeric", day: "numeric" });
				const tone = r.tone || "watch";
				const cough = Number(r.coughCount || 0);
				return `
					<div class="trend-col" data-date="${label}" data-snore="${snore}" data-cough="${cough}">
						<div class="trend-bar ${tone}" style="height:${pct}%;"></div>
						<div class="trend-label">${label}</div>
					</div>
				`;
			}).join("");

			trendUnitsEl.textContent = `Bar scale: 0 to ${maxSnore}s snore. Line scale: 0 to ${maxCough} coughs.`;

			window.requestAnimationFrame(() => {
				const cols = Array.from(trendBarsEl.querySelectorAll(".trend-col"));
				if (!cols.length) {
					trendLineEl.innerHTML = "";
					trendTooltipEl.classList.remove("show");
					return;
				}

				for (const col of cols) {
					col.addEventListener("mousemove", (event) => {
						const date = col.getAttribute("data-date") || "";
						const snore = col.getAttribute("data-snore") || "0";
						const cough = col.getAttribute("data-cough") || "0";
						trendTooltipEl.innerHTML = `${date}<br>Snore: ${snore}s<br>Cough: ${cough}x`;
						trendTooltipEl.style.left = `${event.clientX}px`;
						trendTooltipEl.style.top = `${event.clientY - 10}px`;
						trendTooltipEl.classList.add("show");
					});

					col.addEventListener("mouseleave", () => {
						trendTooltipEl.classList.remove("show");
					});
				}

				const chartRect = trendBarsEl.getBoundingClientRect();
				const chartW = Math.max(1, chartRect.width);
				const chartH = Math.max(1, chartRect.height);
				const topPad = 10;
				const bottomPad = 16;

				const points = cols.map((col, idx) => {
					const r = col.getBoundingClientRect();
					const x = (r.left - chartRect.left) + (r.width / 2);
					const cough = Number(recent[idx].coughCount || 0);
					const ratio = maxCough <= 0 ? 0 : cough / maxCough;
					const y = (chartH - bottomPad) - ratio * (chartH - topPad - bottomPad);
					return { x, y, cough };
				});

				const polyPoints = points.map((p) => `${p.x.toFixed(2)},${p.y.toFixed(2)}`).join(" ");
				trendLineEl.setAttribute("viewBox", `0 0 ${chartW} ${chartH}`);
				trendLineEl.innerHTML = `
					<polyline points="${polyPoints}" fill="none" stroke="#f43f5e" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"></polyline>
					${points.map((p) => `<circle cx="${p.x.toFixed(2)}" cy="${p.y.toFixed(2)}" r="3.5" fill="#f43f5e"></circle>`).join("")}
				`;
			});
		}

		function renderReport(report) {
			const coughItems = report.coughTimes.length
				? report.coughTimes.map((t) => `<li>${t}</li>`).join("")
				: "<li>No cough events detected.</li>";
			const snoreItems = report.snoreEvents.length
				? report.snoreEvents.map((e) => `<li>${e.start} (${e.durationSec}s)</li>`).join("")
				: "<li>No snore events detected.</li>";

			reportEl.innerHTML = `
				<div class="badge ${report.tone}">${report.label}</div>
				<div><strong>You coughed ${report.coughCount} times.</strong></div>
				<ul class="list">${coughItems}</ul>
				<div><strong>You snored about ${report.snoreSeconds} seconds total.</strong></div>
				<ul class="list">${snoreItems}</ul>
				<div class="muted">Session: ${report.sessionStart} to ${report.sessionEnd} (${report.sessionDuration})</div>
				<div class="muted">${report.note}</div>
			`;
		}

		async function startTracking() {
			if (listening) return;
			if (location.protocol === "file:") {
				setStatus("Open with http://localhost, not file://, to use microphone.", true);
				return;
			}

			try {
				setStatus("Loading model...");
				const model = await ensureModel();
				startSessionState();

				await model.listen((result) => {
					const scores = Array.from(result.scores || []);
					const nowMs = Date.now();
					maybeRecordCough(scores, nowMs);
					maybeTrackSnore(scores, nowMs);
				}, {
					includeSpectrogram: false,
					probabilityThreshold: 0,
					invokeCallbackOnNoiseAndUnknown: true,
					overlapFactor: 0.5
				});

				listening = true;
				trackBtn.textContent = "Stop";
				trackBtn.classList.add("stop");
				setTrackingTheme(true);
				setStatus("Tracking started. Leave this running overnight.");
				timer = window.setInterval(updateClock, 1000);
				updateClock();
			} catch (error) {
				setTrackingTheme(false);
				setStatus(`Could not start: ${error && error.message ? error.message : error}`, true);
			}
		}

		function stopTracking() {
			if (!listening || !recognizer || !session) return;

			recognizer.stopListening();
			listening = false;
			const endMs = Date.now();
			finalizeOpenSnore(endMs);

			if (timer) {
				window.clearInterval(timer);
				timer = null;
			}

			const totalSnoreMs = session.snoreEvents.reduce((acc, e) => acc + e.durationMs, 0);
			const snoreSeconds = formatSeconds(totalSnoreMs);
			const coughCount = session.coughTimes.length;
			const sessionDurationMs = endMs - session.startMs;
			const sessionMinutes = Math.max(1, Math.round(sessionDurationMs / 60000));
			const durationHours = Math.floor(sessionMinutes / 60);
			const durationRemainMinutes = sessionMinutes % 60;
			const sessionDuration = `${durationHours}h ${durationRemainMinutes}m`;

			const assessment = grade(coughCount, snoreSeconds);
			const report = {
				id: session.id,
				label: assessment.label,
				tone: assessment.tone,
				note: assessment.note,
				coughCount,
				coughTimes: session.coughTimes.map((ms) => toTime(ms)),
				snoreSeconds,
				snoreEvents: session.snoreEvents.map((e) => ({
					start: toTime(e.startMs),
					durationSec: formatSeconds(e.durationMs)
				})),
				sessionStart: toTime(session.startMs),
				sessionEnd: toTime(endMs),
				sessionDuration,
				createdAt: new Date().toISOString()
			};

			saveReport(report);
			renderReport(report);
			renderTrend();

			trackBtn.textContent = "Start";
			trackBtn.classList.remove("stop");
			setTrackingTheme(false);
			setStatus("Tracking stopped. Morning report ready.");
			clockEl.textContent = "";
			session = null;
		}

		trackBtn.addEventListener("click", () => {
			if (!listening) {
				startTracking();
			} else {
				stopTracking();
			}
		});

		window.addEventListener("beforeunload", () => {
			if (listening) {
				stopTracking();
			}
		});

		renderTrend();