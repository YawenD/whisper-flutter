import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:flutter_whisper_ggml/src/speech_queue.dart';

QueuedSpeech speech(int start, int length, [double value = 1]) =>
    QueuedSpeech(Float32List(length)..fillRange(0, length, value), start);

void main() {
  SpeechQueue queue({int batch = 100, int gap = 10, int backlog = 1000}) =>
      SpeechQueue(
        maxBatchSamples: batch,
        mergeGapSamples: gap,
        maxBacklogSamples: backlog,
      );

  test('a single segment keeps its own span', () {
    final q = queue()..add(speech(500, 40));
    final batch = q.take();
    expect([batch.start, batch.end, batch.samples.length], [500, 540, 40]);
    expect(q.isEmpty, isTrue);
  });

  test('merged segments span from the first start to the last end', () {
    final q = queue()
      ..add(speech(100, 30, 1))
      ..add(speech(200, 20, 2))
      ..add(speech(400, 30, 3));
    final batch = q.take();
    expect(batch.start, 100);
    expect(batch.end, 430);
    // 30 + gap 10 + 20 + gap 10 + 30 samples, the gaps silent.
    expect(batch.samples.length, 100);
    expect(batch.samples[29], 1);
    expect(batch.samples[30], 0);
    expect(batch.samples[40], 2);
    expect(batch.samples[70], 3);
  });

  test('a batch stops before the engine window', () {
    final q = queue(batch: 60)
      ..add(speech(0, 30))
      ..add(speech(100, 30))
      ..add(speech(200, 10));
    final first = q.take();
    expect([first.start, first.end], [0, 30]);
    final second = q.take();
    expect([second.start, second.end], [100, 210]);
  });

  test('the backlog drops the oldest speech and reports it', () {
    final q = queue(backlog: 50);
    expect(q.add(speech(0, 30)), 0);
    expect(q.add(speech(100, 30)), 30);
    expect(q.take().start, 100);
    expect(q.isEmpty, isTrue);
  });

  test('the newest segment is kept even beyond the backlog', () {
    final q = queue(backlog: 10);
    expect(q.add(speech(0, 40)), 0);
    expect(q.take().end, 40);
  });

  test('empty speech is ignored', () {
    final q = queue()..add(speech(0, 0));
    expect(q.isEmpty, isTrue);
  });

  group('batching', () {
    bool ready(
      SpeechQueue q, {
      int now = 0,
      bool speaking = false,
      int min = 100,
      int silence = 50,
    }) => q.isReady(
      now: now,
      speaking: speaking,
      minSamples: min,
      silenceSamples: silence,
    );

    test('nothing queued is never ready', () {
      expect(ready(queue(), now: 10000, min: 0), isFalse);
    });

    test('without a minimum every segment goes at once', () {
      final q = queue()..add(speech(0, 10));
      expect(ready(q, now: 10, speaking: true, min: 0), isTrue);
    });

    test('short speech waits for more, at the end of a segment', () {
      final q = queue()..add(speech(0, 60));
      expect(ready(q, now: 70, speaking: true), isFalse);
      q.add(speech(80, 50)); // a second sentence ended: 110 queued
      expect(q.speechSamples, 110);
      expect(ready(q, now: 130, speaking: true), isTrue);
    });

    test('held speech goes after a silence', () {
      final q = queue()..add(speech(0, 30));
      expect(ready(q, now: 70), isFalse); // 40 samples of silence
      expect(ready(q, now: 80), isTrue); // 50
    });

    test('the silence counts from the last speech heard', () {
      final q = queue()..add(speech(0, 30));
      // Speech heard at 60, not yet a segment (detector lost it briefly).
      expect(
        q.isReady(
          now: 100,
          speaking: false,
          minSamples: 100,
          silenceSamples: 50,
          lastSpeech: 60,
        ),
        isFalse,
      );
      expect(
        q.isReady(
          now: 110,
          speaking: false,
          minSamples: 100,
          silenceSamples: 50,
          lastSpeech: 60,
        ),
        isTrue,
      );
    });

    test('speech in progress keeps it held', () {
      final q = queue()..add(speech(0, 30));
      expect(ready(q, now: 500, speaking: true), isFalse);
    });

    test('a preview merges the held speech and the one in progress', () {
      final q = queue()
        ..add(speech(100, 30, 1))
        ..add(speech(200, 20, 2));
      final p = q.preview(speech(300, 10, 3))!;
      expect([p.start, p.end, p.samples.length], [100, 310, 80]);
      expect(p.samples[79], 3);
      // Left in the queue.
      expect(q.speechSamples, 50);
      expect(q.take().end, 220);
    });

    test('a preview keeps the newest speech within the window', () {
      final q = queue(batch: 60)
        ..add(speech(0, 30))
        ..add(speech(100, 30));
      final p = q.preview(speech(200, 20))!;
      expect([p.start, p.end], [100, 220]);
    });

    test('a preview of nothing is null', () {
      expect(queue().preview(), isNull);
      expect(queue().preview(speech(0, 0)), isNull);
    });
  });
}
