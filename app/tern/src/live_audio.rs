//! The live audio this window hosts for a pane's program on another
//! machine (the TSP feature `live-audio`).
//!
//! Built with `omp-voice` only when the optional `live-audio` Cargo feature
//! is enabled; otherwise provides a clean disabled stub so default builds
//! carry no external `oh-my-pi` voice dependency.

#[cfg(feature = "live-audio")]
mod enabled {
	use std::{
		collections::HashMap,
		sync::{
			Arc, Weak,
			atomic::{AtomicBool, AtomicU32, Ordering},
		},
		time::Duration,
	};

	use omp_voice::live::{AudioProcessing, LiveCallbacks, LiveOptions, LivePeerCore};
	use parking_lot::Mutex;
	use stencil_thread::Qos;

	use crate::{
		daemon::{
			client::Client,
			wire::{LiveAsk, LiveEvent, LiveOp},
		},
		session::hosts::HostId,
		settings::Settings,
	};

	const LEVELS_EVERY: Duration = Duration::from_millis(50);
	const OFFERED: &str = "the call is already offered";
	const NO_CALL: &str = "no such call";

	/// The devices a call opens and how its microphone is cleaned.
	#[derive(Clone, Debug)]
	pub struct Media {
		/// The microphone's id (`None`: system default).
		pub input:      Option<String>,
		/// The speaker's id (`None`: system default).
		pub output:     Option<String>,
		/// Echo cancellation, noise suppression and auto gain.
		pub processing: AudioProcessing,
	}

	impl Media {
		/// Reads device and audio processing preferences from `settings`.
		#[must_use]
		pub fn of(settings: &Settings) -> Self {
			let id = |id: &str| (!id.is_empty()).then(|| id.to_owned());
			Self {
				input:      id(&settings.live_input),
				output:     id(&settings.live_output),
				processing: AudioProcessing {
					echo_cancellation: settings.live_echo_cancellation,
					noise_suppression: settings.live_noise_suppression,
					auto_gain:         settings.live_auto_gain,
				},
			}
		}

		fn options(&self) -> LiveOptions {
			LiveOptions {
				audio_dump_dir: None,
				input_device:   self.input.clone(),
				output_device:  self.output.clone(),
				processing:     self.processing,
			}
		}
	}

	type Key = (HostId, u64, u64, String);
	type Shared = Mutex<HashMap<Key, Arc<Hosted>>>;

	/// The live audio calls this window hosts.
	#[derive(Clone, Default)]
	pub struct LiveAudio {
		calls: Arc<Shared>,
	}

	struct Hosted {
		peer:   Arc<LivePeerCore>,
		levels: Arc<Levels>,
	}

	#[derive(Default)]
	struct Levels {
		input:   AtomicU32,
		output:  AtomicU32,
		stopped: AtomicBool,
	}

	impl Levels {
		#[expect(clippy::cast_possible_truncation, reason = "levels in [0, 1]")]
		fn heard(&self, input: f64, output: f64) {
			self
				.input
				.store((input as f32).to_bits(), Ordering::Relaxed);
			self
				.output
				.store((output as f32).to_bits(), Ordering::Relaxed);
		}

		fn take(&self) -> (f32, f32) {
			let input = f32::from_bits(self.input.load(Ordering::Relaxed));
			let output = f32::from_bits(self.output.load(Ordering::Relaxed));
			(input, output)
		}
	}

	impl Hosted {
		fn stop(&self) {
			self.levels.stopped.store(true, Ordering::Relaxed);
			let peer = Arc::clone(&self.peer);
			stencil_os::io(Qos::Interactive).spawn(async move { peer.close().await });
		}
	}

	impl LiveAudio {
		/// Acts on a program's live-audio query and answers it.
		pub fn call(
			&self,
			host: HostId,
			client: &Client,
			(pane, call, conn): (u64, String, u64),
			ask: LiveAsk,
			media: &Media,
		) {
			if client.conn_id() != conn {
				return;
			}
			let key = (host, conn, pane, call);
			match ask {
				LiveAsk::Offer => self.offer(key, client, media),
				LiveAsk::Answer { sdp } => {
					let Some(hosted) = self.calls.lock().get(&key).cloned() else {
						answer(client, key, LiveOp::Answer, Err(NO_CALL.to_owned()));
						return;
					};
					let client = client.clone();
					stencil_os::io(Qos::Interactive).spawn(async move {
						let applied = hosted.peer.accept_answer(sdp).await.map(|()| None);
						answer(&client, key, LiveOp::Answer, applied);
					});
				},
				LiveAsk::Mute { muted } => {
					let muting = match self.calls.lock().get(&key) {
						Some(hosted) => {
							hosted.peer.set_muted(muted);
							Ok(None)
						},
						None => Err(NO_CALL.to_owned()),
					};
					answer(client, key, LiveOp::Mute, muting);
				},
				LiveAsk::Close => {
					let hosted = self.calls.lock().remove(&key);
					let client = client.clone();
					match hosted {
						Some(hosted) => {
							hosted.levels.stopped.store(true, Ordering::Relaxed);
							stencil_os::io(Qos::Interactive).spawn(async move {
								hosted.peer.close().await;
								answer(&client, key, LiveOp::Close, Ok(None));
							});
						},
						None => answer(&client, key, LiveOp::Close, Ok(None)),
					}
				},
			}
		}

		fn offer(&self, key: Key, client: &Client, media: &Media) {
			if self.calls.lock().contains_key(&key) {
				answer(client, key, LiveOp::Offer, Err(OFFERED.to_owned()));
				return;
			}
			let levels = Arc::new(Levels::default());
			let peer = Arc::new(LivePeerCore::new(
				callbacks(Arc::downgrade(&self.calls), key.clone(), client, &levels),
				media.options(),
			));
			let hosted = Arc::new(Hosted { peer, levels });
			self.calls.lock().insert(key.clone(), Arc::clone(&hosted));
			let calls = Arc::downgrade(&self.calls);
			let client = client.clone();
			stencil_os::io(Qos::Interactive).spawn(async move {
				let offered = Box::pin(hosted.peer.create_offer()).await;
				if offered.is_err() {
					forget(&calls, &key);
					hosted.stop();
				} else {
					report_levels(&client, &key, &hosted.levels);
				}
				answer(&client, key, LiveOp::Offer, offered.map(Some));
			});
		}

		/// Drops calls tied to superseded connections of `host`.
		pub fn reconnected(&self, host: HostId, conn: Option<u64>) {
			let mut ended = Vec::new();
			self.calls.lock().retain(|key, hosted| {
				let keep = key.0 != host || Some(key.1) == conn;
				if !keep {
					ended.push(Arc::clone(hosted));
				}
				keep
			});
			for hosted in ended {
				hosted.stop();
			}
		}
	}

	fn callbacks(
		calls: Weak<Shared>,
		key: Key,
		client: &Client,
		levels: &Arc<Levels>,
	) -> LiveCallbacks {
		let heard = Arc::clone(levels);
		let client = client.clone();
		LiveCallbacks {
			event:   Box::new(|_| {}),
			levels:  Box::new(move |input, output| heard.heard(input, output)),
			failure: Box::new(move |error| {
				if let Some(hosted) = forget(&calls, &key) {
					hosted.stop();
				}
				let (_, _, pane, call) = key.clone();
				client.tell_live(pane, call, LiveEvent::Ended { error: Some(error) });
			}),
		}
	}

	fn forget(calls: &Weak<Shared>, key: &Key) -> Option<Arc<Hosted>> {
		calls.upgrade()?.lock().remove(key)
	}

	fn report_levels(client: &Client, key: &Key, levels: &Arc<Levels>) {
		let (client, levels) = (client.clone(), Arc::clone(levels));
		let (_, _, pane, call) = key.clone();
		stencil_os::io(Qos::Interactive).spawn(async move {
			let mut tick = tokio::time::interval(LEVELS_EVERY);
			tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
			let mut last = (0.0, 0.0);
			loop {
				tick.tick().await;
				if levels.stopped.load(Ordering::Relaxed) {
					return;
				}
				let (input, output) = levels.take();
				if (input, output) != last {
					last = (input, output);
					client.tell_live(pane, call.clone(), LiveEvent::Levels { input, output });
				}
			}
		});
	}

	fn answer(client: &Client, key: Key, op: LiveOp, done: Result<Option<String>, String>) {
		let (_, _, pane, call) = key;
		let (sdp, error) = match done {
			Ok(sdp) => (sdp, None),
			Err(error) => (None, Some(error)),
		};
		client.answer_live(pane, call, op, sdp, error);
	}
}

#[cfg(not(feature = "live-audio"))]
mod disabled {
	use crate::{
		daemon::{
			client::Client,
			wire::{LiveAsk, LiveOp},
		},
		session::hosts::HostId,
		settings::Settings,
	};

	/// Stub media settings when the `live-audio` feature is disabled.
	#[derive(Clone, Debug, Default)]
	pub struct Media;

	impl Media {
		/// Returns the disabled stub media configuration.
		#[must_use]
		pub const fn of(_settings: &Settings) -> Self {
			Self
		}
	}

	/// Stub live-audio host when the `live-audio` feature is disabled.
	#[derive(Clone, Default)]
	pub struct LiveAudio;

	impl LiveAudio {
		/// Answers `offer` with a disabled error and ignores other ops.
		pub fn call(
			&self,
			_host: HostId,
			client: &Client,
			(pane, call, conn): (u64, String, u64),
			ask: LiveAsk,
			_media: &Media,
		) {
			if client.conn_id() != conn {
				return;
			}
			if matches!(ask, LiveAsk::Offer) {
				client.answer_live(
					pane,
					call,
					LiveOp::Offer,
					None,
					Some(String::from("live audio is disabled in this build")),
				);
			}
		}

		/// No-op when `live-audio` is disabled.
		pub const fn reconnected(&self, _host: HostId, _conn: Option<u64>) {}
	}
}

#[cfg(not(feature = "live-audio"))]
pub use self::disabled::{LiveAudio, Media};
#[cfg(feature = "live-audio")]
pub use self::enabled::{LiveAudio, Media};
