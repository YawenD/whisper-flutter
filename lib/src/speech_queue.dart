import 'dart:typed_data';

/// Speech waiting for inference, with its position in the captured audio.
class QueuedSpeech {
  const QueuedSpeech(this.samples, this.start);

  final Float32List samples;

  /// Position of the first sample in the captured audio, in samples since
  /// listening started.
  final int start;

  /// Position just after the last sample.
  int get end => start + samples.length;
}

/// Bounded queue of speech segments, merged into batches for inference.
///
/// Pure Dart (no engine, no microphone) so the merging and dropping rules can
/// be tested on their own.
class SpeechQueue {
  SpeechQueue({
    required this.maxBatchSamples,
    required this.mergeGapSamples,
    required this.maxBacklogSamples,
  });

  /// A merged batch stays below this (the engine's window).
  final int maxBatchSamples;

  /// Silence inserted between merged segments so the engine sees the boundary.
  final int mergeGapSamples;

  /// Queued speech beyond this is dropped, oldest first.
  final int maxBacklogSamples;

  final List<QueuedSpeech> _items = [];
  int _samples = 0;

  bool get isEmpty => _items.isEmpty;
  bool get isNotEmpty => _items.isNotEmpty;

  /// Speech samples waiting (gaps excluded).
  int get speechSamples => _samples;

  /// Position just after the newest queued speech. Only when not empty.
  int get end => _items.last.end;

  void clear() {
    _items.clear();
    _samples = 0;
  }

  /// Adds [speech] and returns the number of samples dropped to stay within
  /// the backlog (0 most of the time). The newest segment is always kept.
  int add(QueuedSpeech speech) {
    if (speech.samples.isEmpty) return 0;
    _items.add(speech);
    _samples += speech.samples.length;
    var dropped = 0;
    while (_samples > maxBacklogSamples && _items.length > 1) {
      final oldest = _items.removeAt(0);
      _samples -= oldest.samples.length;
      dropped += oldest.samples.length;
    }
    return dropped;
  }

  /// Whether the queued speech should go to the engine at [now] (in samples
  /// since listening started): once [minSamples] of speech are waiting (the
  /// segments are complete, so no sentence is cut), or, with less waiting,
  /// after [silenceSamples] without speech. [speaking]: speech in progress;
  /// [lastSpeech]: when speech was last heard, queued or not (a sentence
  /// still being formed counts, even if the detector briefly lost it).
  bool isReady({
    required int now,
    required bool speaking,
    required int minSamples,
    required int silenceSamples,
    int lastSpeech = 0,
  }) {
    if (isEmpty) return false;
    if (_samples >= minSamples) return true;
    final quietSince = lastSpeech > end ? lastSpeech : end;
    return !speaking && now - quietSince >= silenceSamples;
  }

  /// Takes the oldest segments, merged up to [maxBatchSamples]. The batch
  /// spans from the first segment's start to the last one's end; its samples
  /// are the segments separated by [mergeGapSamples] of silence.
  QueuedSpeech take() {
    final parts = <QueuedSpeech>[_items.removeAt(0)];
    var total = parts.first.samples.length;
    while (_items.isNotEmpty &&
        total + mergeGapSamples + _items.first.samples.length <=
            maxBatchSamples) {
      total += mergeGapSamples + _items.first.samples.length;
      parts.add(_items.removeAt(0));
    }
    for (final p in parts) {
      _samples -= p.samples.length;
    }
    return _merge(parts);
  }

  /// Everything waiting, followed by [current] (the speech in progress),
  /// merged like [take] but left in the queue: what the next batch will
  /// probably say. Keeps the newest speech when it exceeds
  /// [maxBatchSamples]. Null when there is nothing at all.
  QueuedSpeech? preview([QueuedSpeech? current]) {
    final all = [
      ..._items,
      if (current != null && current.samples.isNotEmpty) current,
    ];
    if (all.isEmpty) return null;
    final parts = <QueuedSpeech>[all.removeLast()];
    var total = parts.first.samples.length;
    while (all.isNotEmpty &&
        total + mergeGapSamples + all.last.samples.length <= maxBatchSamples) {
      total += mergeGapSamples + all.last.samples.length;
      parts.insert(0, all.removeLast());
    }
    return _merge(parts);
  }

  QueuedSpeech _merge(List<QueuedSpeech> parts) {
    if (parts.length == 1) return parts.first;
    final total =
        parts.fold<int>(0, (n, p) => n + p.samples.length) +
        mergeGapSamples * (parts.length - 1);
    final merged = Float32List(total); // zero-filled gaps
    var offset = 0;
    for (final p in parts) {
      merged.setRange(offset, offset + p.samples.length, p.samples);
      offset += p.samples.length + mergeGapSamples;
    }
    return _Batch(merged, parts.first.start, parts.last.end);
  }
}

/// Merged segments: the gaps make its samples shorter than its span.
class _Batch extends QueuedSpeech {
  const _Batch(super.samples, super.start, this._end);

  final int _end;

  @override
  int get end => _end;
}
