import argparse
from collections import deque
import importlib
import json
from pathlib import Path
import threading
import time

import numpy as np
import tensorflow as tf


def load_labels(metadata_path: Path) -> list[str]:
	with metadata_path.open("r", encoding="utf-8") as file:
		metadata = json.load(file)

	labels = metadata.get("wordLabels", [])
	if not labels:
		raise ValueError("No labels found in metadata.json under 'wordLabels'.")
	return labels


def load_sounddevice_module():
	try:
		return importlib.import_module("sounddevice")
	except ImportError as exc:
		raise ImportError(
			"Missing dependency: sounddevice. Install with 'pip install sounddevice'."
		) from exc


class AudioRingBuffer:
	def __init__(self, sample_rate: int, window_seconds: float, history_factor: float = 2.0) -> None:
		self.sample_rate = sample_rate
		self.window_samples = max(1, int(window_seconds * sample_rate))
		self.max_samples = max(self.window_samples, int(self.window_samples * history_factor))
		self._buffer: deque[float] = deque(maxlen=self.max_samples)
		self._lock = threading.Lock()

	def append(self, samples: np.ndarray) -> None:
		with self._lock:
			self._buffer.extend(samples.astype(np.float32).tolist())

	def get_latest_window(self) -> np.ndarray | None:
		with self._lock:
			if len(self._buffer) < self.window_samples:
				return None
			latest = list(self._buffer)[-self.window_samples :]
		return np.asarray(latest, dtype=np.float32)


def preprocess_audio_tm_parity(
	audio: np.ndarray,
	target_height: int,
	target_width: int,
) -> np.ndarray:
	# Teachable Machine speech-commands pipeline uses Browser FFT-like spectrograms.
	frame_length = 1024
	minimum_samples = frame_length + max(target_height - 1, 0)
	if audio.shape[0] < minimum_samples:
		pad = minimum_samples - audio.shape[0]
		audio = np.pad(audio, (0, pad), mode="constant")

	if target_height <= 1:
		frame_step = frame_length
	else:
		frame_step = max(1, int(round((audio.shape[0] - frame_length) / (target_height - 1))))

	waveform = tf.convert_to_tensor(audio, dtype=tf.float32)
	stft = tf.signal.stft(
		waveform,
		frame_length=frame_length,
		frame_step=frame_step,
		fft_length=frame_length,
		pad_end=False,
	)
	spectrogram = tf.abs(stft)

	# Match TM input layout: [time_frames, freq_bins].
	spectrogram = spectrogram[:, :target_width]
	current_frames = int(spectrogram.shape[0])
	if current_frames < target_height:
		pad_frames = target_height - current_frames
		spectrogram = tf.pad(spectrogram, [[pad_frames, 0], [0, 0]])
	elif current_frames > target_height:
		spectrogram = spectrogram[-target_height:, :]

	spectrogram = tf.expand_dims(spectrogram, axis=-1)
	normalized = (spectrogram - tf.reduce_mean(spectrogram)) / (tf.math.reduce_std(spectrogram) + 1e-6)
	return tf.expand_dims(normalized, axis=0).numpy().astype(np.float32)


def preprocess_audio_mel_legacy(
	audio: np.ndarray,
	sample_rate: int,
	target_height: int,
	target_width: int,
) -> np.ndarray:
	waveform = tf.convert_to_tensor(audio, dtype=tf.float32)
	stft = tf.signal.stft(
		waveform,
		frame_length=1024,
		frame_step=256,
		fft_length=1024,
		pad_end=True,
	)
	magnitude = tf.abs(stft)

	mel_matrix = tf.signal.linear_to_mel_weight_matrix(
		num_mel_bins=target_height,
		num_spectrogram_bins=1 + 1024 // 2,
		sample_rate=sample_rate,
		lower_edge_hertz=20.0,
		upper_edge_hertz=float(sample_rate) / 2.0,
	)

	mel_spectrogram = tf.matmul(magnitude, mel_matrix)
	mel_spectrogram = tf.math.log(mel_spectrogram + 1e-6)
	mel_spectrogram = tf.transpose(mel_spectrogram, perm=[1, 0])
	mel_spectrogram = tf.expand_dims(mel_spectrogram, axis=-1)
	resized = tf.image.resize(mel_spectrogram, [target_height, target_width])
	normalized = (resized - tf.reduce_mean(resized)) / (tf.math.reduce_std(resized) + 1e-6)
	return tf.expand_dims(normalized, axis=0).numpy().astype(np.float32)


def predict_probabilities(model: tf.keras.Model, model_input: np.ndarray) -> np.ndarray:
	return model.predict(model_input, verbose=0)[0]


def render_probability_bars(labels: list[str], probabilities: np.ndarray, bar_width: int = 32) -> None:
	print("\033[2J\033[H", end="")
	print("Live audio classification (Ctrl+C to stop)\n")

	for idx, label in enumerate(labels):
		score = float(probabilities[idx]) if idx < len(probabilities) else 0.0
		filled = int(round(score * bar_width))
		bar = "#" * filled + "-" * (bar_width - filled)
		print(f"{label:<20} [{bar}] {score * 100:6.2f}%")

	top_index = int(np.argmax(probabilities))
	top_label = labels[top_index] if top_index < len(labels) else f"class_{top_index}"
	print(f"\nPrediction: {top_label}")


def smooth_probabilities(
	previous: np.ndarray | None,
	current: np.ndarray,
	alpha: float,
) -> np.ndarray:
	if previous is None:
		return current

	smoothed = alpha * previous + (1.0 - alpha) * current
	total = float(np.sum(smoothed))
	if total > 0.0:
		smoothed = smoothed / total
	return smoothed


def main() -> None:
	parser = argparse.ArgumentParser(description="Record audio and classify with a Keras H5 model.")
	parser.add_argument("--model", default="keras_model.h5", help="Path to Keras H5 model file.")
	parser.add_argument("--metadata", default="metadata.json", help="Path to metadata JSON file.")
	parser.add_argument("--duration", type=float, default=1.0, help="Audio window duration in seconds.")
	parser.add_argument("--sample-rate", type=int, default=44100, help="Microphone sample rate.")
	parser.add_argument(
		"--update-interval",
		type=float,
		default=0.08,
		help="Seconds between prediction updates in streaming mode.",
	)
	parser.add_argument("--blocksize", type=int, default=1024, help="Audio stream block size.")
	parser.add_argument(
		"--smoothing",
		type=float,
		default=0.0,
		help="EMA smoothing factor for bar stability (0=no smoothing, 0.99=very smooth).",
	)
	parser.add_argument(
		"--preprocess",
		choices=["tm", "mel"],
		default="tm",
		help="Feature extraction mode: 'tm' for Teachable Machine parity, 'mel' for legacy pipeline.",
	)
	parser.add_argument("--once", action="store_true", help="Record once and exit.")
	args = parser.parse_args()

	model_path = Path(args.model)
	metadata_path = Path(args.metadata)

	if not model_path.exists():
		raise FileNotFoundError(f"Model file not found: {model_path}")
	if not metadata_path.exists():
		raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

	model = tf.keras.models.load_model(model_path)
	labels = load_labels(metadata_path)
	sd_module = load_sounddevice_module()

	input_shape = model.input_shape
	if len(input_shape) != 4:
		raise ValueError(f"Expected 4D model input shape, got {input_shape}")

	target_height = int(input_shape[1])
	target_width = int(input_shape[2])
	smoothing = min(max(args.smoothing, 0.0), 0.99)
	update_interval = max(args.update_interval, 0.02)
	smoothed_probabilities: np.ndarray | None = None
	audio_buffer = AudioRingBuffer(sample_rate=args.sample_rate, window_seconds=args.duration)
	stop_event = threading.Event()

	def audio_callback(indata, frames, time_info, status) -> None:
		_ = frames, time_info
		if status:
			# Keep stream alive even if occasional over/under-runs happen.
			pass
		if stop_event.is_set():
			return
		mono = np.squeeze(indata, axis=1)
		audio_buffer.append(mono)

	print(f"Starting live classification (preprocess={args.preprocess})...")
	try:
		with sd_module.InputStream(
			samplerate=args.sample_rate,
			channels=1,
			dtype="float32",
			blocksize=args.blocksize,
			callback=audio_callback,
		):
			while True:
				audio = audio_buffer.get_latest_window()
				if audio is None:
					time.sleep(0.01)
					continue

				if args.preprocess == "tm":
					model_input = preprocess_audio_tm_parity(
						audio=audio,
						target_height=target_height,
						target_width=target_width,
					)
				else:
					model_input = preprocess_audio_mel_legacy(
						audio=audio,
						sample_rate=args.sample_rate,
						target_height=target_height,
						target_width=target_width,
					)

				probabilities = predict_probabilities(model=model, model_input=model_input)
				smoothed_probabilities = smooth_probabilities(
					previous=smoothed_probabilities,
					current=probabilities,
					alpha=smoothing,
				)
				render_probability_bars(labels=labels, probabilities=smoothed_probabilities)

				if args.once:
					break
				time.sleep(update_interval)
	except KeyboardInterrupt:
		stop_event.set()
		print("\nStopped.")


if __name__ == "__main__":
	main()
