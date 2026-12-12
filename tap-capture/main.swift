import Foundation
import CoreAudio
import AudioToolbox

// MARK: - Utilities

func osStatusName(_ status: OSStatus) -> String {
    if status == noErr { return "noErr" }
    let be = status.bigEndian
    let bytes = withUnsafeBytes(of: be) { Array($0) }
    let chars = bytes.map { (32..<127).contains($0) ? Character(UnicodeScalar($0)) : "?" }
    return "'\(String(chars))' (\(status))"
}

// MARK: - WAV writer (16-bit PCM, mono, 16 kHz)

final class WavWriter {
    private let path: String
    private var file: FileHandle?
    private var dataBytes: UInt32 = 0

    init?(path: String, sampleRate: UInt32) {
        self.path = path
        FileManager.default.createFile(atPath: path, contents: nil)
        guard let fh = FileHandle(forWritingAtPath: path) else { return nil }
        self.file = fh
        var h = Data()
        func le32(_ v: UInt32) { h.append(contentsOf: withUnsafeBytes(of: v.littleEndian) { Array($0) }) }
        func le16(_ v: UInt16) { h.append(contentsOf: withUnsafeBytes(of: v.littleEndian) { Array($0) }) }
        h.append(contentsOf: Array("RIFF".utf8)); le32(0)
        h.append(contentsOf: Array("WAVE".utf8))
        h.append(contentsOf: Array("fmt ".utf8)); le32(16); le16(1); le16(1)
        le32(sampleRate); le32(sampleRate * 2); le16(2); le16(16)
        h.append(contentsOf: Array("data".utf8)); le32(0)
        fh.write(h)
    }

    func append(_ samples: [Int16]) {
        guard !samples.isEmpty, let fh = file else { return }
        var d = Data(capacity: samples.count * 2)
        for s in samples {
            var v = s.littleEndian
            withUnsafeBytes(of: &v) { d.append(contentsOf: $0) }
        }
        fh.write(d)
        dataBytes &+= UInt32(d.count)
    }

    func close() {
        guard let fh = file else { return }
        do {
            try fh.seek(toOffset: 4)
            fh.write(Data(withUnsafeBytes(of: (36 &+ dataBytes).littleEndian) { Array($0) }))
            try fh.seek(toOffset: 40)
            fh.write(Data(withUnsafeBytes(of: dataBytes.littleEndian) { Array($0) }))
            try fh.close()
        } catch {
            print("warning: wav finalize failed: \(error)")
        }
        file = nil
        print("wrote \(dataBytes) bytes of PCM -> \(path)")
    }
}

// MARK: - Output sink

/// Where converted 16 kHz mono int16 samples go: either a WAV file (batch mode)
/// or raw PCM on stdout (streaming mode, consumed by the live pipeline).
protocol SampleSink: AnyObject {
    func write(_ samples: [Int16])
    func finish()
}

extension WavWriter: SampleSink {
    func write(_ samples: [Int16]) { append(samples) }
    func finish() { close() }
}

/// Raw little-endian PCM16 to stdout, flushed continuously so a reader on the
/// other end of the pipe sees audio in near real time.
final class StdoutSink: SampleSink {
    private let lock = NSLock()
    private var bytes: UInt64 = 0

    func write(_ samples: [Int16]) {
        guard !samples.isEmpty else { return }
        var buf = [UInt8]()
        buf.reserveCapacity(samples.count * 2)
        for s in samples {
            let v = s.littleEndian
            buf.append(UInt8(truncatingIfNeeded: v))
            buf.append(UInt8(truncatingIfNeeded: v >> 8))
        }
        lock.lock()
        buf.withUnsafeBufferPointer { p in
            var off = 0
            while off < p.count {
                let n = _DarwinFoundation3.write(1, p.baseAddress! + off, p.count - off)
                if n <= 0 { break }
                off += n
            }
        }
        bytes &+= UInt64(samples.count * 2)
        lock.unlock()
    }

    func finish() {}
}

// MARK: - Conversion: resample to 16 kHz, emit interleaved stereo int16
//
// Channel layout downstream: channel 0 = system audio (the other people),
// channel 1 = microphone (you). Keeping them separate is what lets the
// pipeline label "我" without knowing anything about voice fingerprints.

final class MicState {
    let srcRate: Double
    let channels: Int
    let bytesPerSample: Int
    let isFloat: Bool
    // Latest resampled mono block, handed to CaptureState on each tap callback.
    private var pending: [Float] = []
    private let lock = NSLock()
    var frames: UInt64 = 0
    var peak: Float = 0

    init(srcRate: Double, channels: Int, bytesPerSample: Int, isFloat: Bool) {
        self.srcRate = srcRate > 0 ? srcRate : 48000
        self.channels = max(1, channels)
        self.bytesPerSample = bytesPerSample
        self.isFloat = isFloat
    }

    func readSample(_ base: UnsafePointer<UInt8>, _ offset: Int) -> Float {
        if isFloat && bytesPerSample == 4 {
            return UnsafeRawPointer(base + offset).load(as: Float32.self)
        } else if isFloat && bytesPerSample == 8 {
            return Float(UnsafeRawPointer(base + offset).load(as: Double.self))
        } else if bytesPerSample == 2 {
            return Float(UnsafeRawPointer(base + offset).load(as: Int16.self)) / 32768.0
        } else if bytesPerSample == 4 {
            return Float(UnsafeRawPointer(base + offset).load(as: Int32.self)) / 2147483648.0
        }
        return 0
    }

    func consume(_ ablPtr: UnsafePointer<AudioBufferList>, frameCount: Int) {
        guard frameCount > 0 else { return }
        let abl = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: ablPtr))
        guard abl.count > 0, abl[0].mData != nil else { return }
        let interleaved = abl.count == 1
        var mono = [Float](repeating: 0, count: frameCount)
        for f in 0..<frameCount {
            var sum: Float = 0
            if interleaved {
                let base = abl[0].mData!.assumingMemoryBound(to: UInt8.self)
                for c in 0..<channels { sum += readSample(base, (f * channels + c) * bytesPerSample) }
                sum /= Float(channels)
            } else {
                var used: Float = 0
                for c in 0..<abl.count {
                    guard let d = abl[c].mData else { continue }
                    sum += readSample(d.assumingMemoryBound(to: UInt8.self), f * bytesPerSample)
                    used += 1
                }
                sum /= max(1, used)
            }
            mono[f] = sum
            if abs(sum) > peak { peak = abs(sum) }
        }
        // Resample to 16 kHz with a simple linear interpolation, matching the
        // tap path so both channels land on the same timeline.
        var out = [Float]()
        out.reserveCapacity(Int(Double(frameCount) * 16000 / srcRate) + 2)
        var phase = 0.0
        var i = 0
        while i < frameCount {
            let a = mono[i]
            let b = (i + 1 < frameCount) ? mono[i + 1] : a
            out.append(a + (b - a) * Float(phase))
            phase += srcRate / 16000
            while phase >= 1.0 { phase -= 1.0; i += 1 }
        }
        lock.lock()
        frames &+= UInt64(frameCount)
        pending = out
        lock.unlock()
    }

    /// Takes and clears the most recent block.
    func takePending() -> [Float] {
        lock.lock(); defer { lock.unlock() }
        let p = pending
        pending = []
        return p
    }
}

final class CaptureState {
    let srcRate: Double
    let dstRate: Double = 16000
    let channels: Int
    let bytesPerSample: Int
    let isFloat: Bool
    let writer: SampleSink
    // When present, a second channel is interleaved into the output.
    var mic: MicState?

    private var phase: Double = 0
    private var micPhase: Double = 0
    private let lock = NSLock()
    var frames: UInt64 = 0
    var samplesOut: UInt64 = 0
    var peak: Float = 0
    var micPeak: Float = 0

    init(srcRate: Double, channels: Int, bytesPerSample: Int, isFloat: Bool, writer: SampleSink) {
        self.srcRate = srcRate > 0 ? srcRate : 48000
        self.channels = max(1, channels)
        self.bytesPerSample = bytesPerSample
        self.isFloat = isFloat
        self.writer = writer
    }

    private func readSample(_ base: UnsafePointer<UInt8>, _ offset: Int) -> Float {
        if isFloat && bytesPerSample == 4 {
            return UnsafeRawPointer(base + offset).load(as: Float32.self)
        } else if isFloat && bytesPerSample == 8 {
            return Float(UnsafeRawPointer(base + offset).load(as: Double.self))
        } else if bytesPerSample == 2 {
            return Float(UnsafeRawPointer(base + offset).load(as: Int16.self)) / 32768.0
        } else if bytesPerSample == 4 {
            return Float(UnsafeRawPointer(base + offset).load(as: Int32.self)) / 2147483648.0
        }
        return 0
    }

    func consume(_ ablPtr: UnsafePointer<AudioBufferList>, frameCount: Int) {
        guard frameCount > 0 else { return }
        let abl = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: ablPtr))
        guard abl.count > 0, abl[0].mData != nil else { return }

        let interleaved = abl.count == 1
        let n = frameCount
        var mono = [Float](repeating: 0, count: n)

        for f in 0..<n {
            var sum: Float = 0
            if interleaved {
                let base = abl[0].mData!.assumingMemoryBound(to: UInt8.self)
                for c in 0..<channels { sum += readSample(base, (f * channels + c) * bytesPerSample) }
                sum /= Float(channels)
            } else {
                var used: Float = 0
                for c in 0..<abl.count {
                    guard let d = abl[c].mData else { continue }
                    sum += readSample(d.assumingMemoryBound(to: UInt8.self), f * bytesPerSample)
                    used += 1
                }
                sum /= max(1, used)
            }
            mono[f] = sum
        }

        // Resample 48k -> 16k.
        var out = [Float]()
        out.reserveCapacity(Int(Double(n) * dstRate / srcRate) + 2)
        var i = 0
        while i < n {
            let a = mono[i]
            let b = (i + 1 < n) ? mono[i + 1] : a
            let v = a + (b - a) * Float(phase)
            if abs(v) > peak { peak = abs(v) }
            out.append(v)
            phase += srcRate / dstRate
            while phase >= 1.0 { phase -= 1.0; i += 1 }
        }

        // Pull whatever microphone audio has arrived. The two devices run on
        // independent clocks, so their block sizes differ; the shorter side is
        // padded with silence rather than dropped, keeping the timeline aligned.
        var micOut: [Float] = []
        if let m = mic {
            micOut = m.takePending()
        }

        var samples = [Int16]()
        if mic != nil {
            let count = max(out.count, micOut.count)
            samples.reserveCapacity(count * 2)
            for k in 0..<count {
                let l = k < out.count ? out[k] : 0
                let r = k < micOut.count ? micOut[k] : 0
                if abs(r) > micPeak { micPeak = abs(r) }
                samples.append(Int16(max(-1.0, min(1.0, l)) * 32767.0))
                samples.append(Int16(max(-1.0, min(1.0, r)) * 32767.0))
            }
        } else {
            samples.reserveCapacity(out.count)
            for v in out {
                samples.append(Int16(max(-1.0, min(1.0, v)) * 32767.0))
            }
        }

        lock.lock()
        frames &+= UInt64(n)
        samplesOut &+= UInt64(samples.count)
        writer.write(samples)
        lock.unlock()
    }
}


/// C-callable trampoline: receives the mic buffer and forwards it to MicState.
func micFrameHandler(refcon: UnsafeMutableRawPointer?,
                          inputData: UnsafePointer<AudioBufferList>?) {
    guard let refcon, let inputData else { return }
    let s = Unmanaged<MicState>.fromOpaque(refcon).takeUnretainedValue()
    let abl = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inputData))
    guard abl.count > 0, abl[0].mDataByteSize > 0 else { return }
    let bpf = max(1, s.channels * s.bytesPerSample)
    s.consume(inputData, frameCount: Int(abl[0].mDataByteSize) / bpf)
}

// MARK: - Args

var outPath = "tap-capture.wav"
var seconds = 10.0
var streamMode = false
// --mic adds the default input device as a second channel (right channel).
var useMic = false
let argv = Array(CommandLine.arguments.dropFirst())
var a = 0
while a < argv.count {
    switch argv[a] {
    case "--out", "-o": a += 1; if a < argv.count { outPath = argv[a] }
    case "--seconds", "-s": a += 1; if a < argv.count, let v = Double(argv[a]) { seconds = v }
    case "--stream":
        // Endless mode: raw PCM16 on stdout until terminated. Used by the live
        // pipeline so recording starts by itself and never stops on its own.
        streamMode = true
    case "--mic":
        // Capture the default input device alongside system audio. Output
        // becomes interleaved stereo: left = others, right = you.
        useMic = true
    default: break
    }
    a += 1
}

// MARK: - Main

// In stream mode stdout carries raw PCM, so logging must not touch fd 1.
// Redirecting fd 1 (dup2) would also redirect StdoutSink's writes, so instead
// we send the human-readable log lines to stderr explicitly.
func logLine(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

logLine("== Core Audio Tap capture ==")
guard tap_api_available() != 0 else {
    logLine("FATAL: Core Audio Tap API unavailable (needs macOS 14.4+)."); exit(2)
}

var tapID = AudioObjectID(kAudioObjectUnknown)
let cs = tap_create_global(1, &tapID)
guard cs == noErr else {
    logLine("FATAL: tap_create_global failed: \(osStatusName(cs))")
    logLine("Likely cause: 'Screen & System Audio Recording' permission not granted.")
    exit(3)
}
let uidPtr = tap_copy_uid(tapID)
let uidText = uidPtr.map { String(cString: $0) } ?? ""
free(uidPtr)
logLine("tap created: id=\(tapID) uid=\(uidText)")

var asbd = AudioStreamBasicDescription()
guard tap_read_format(tapID, &asbd) > 0 else {
    logLine("FATAL: cannot read tap format"); exit(4)
}
let ch = Int(asbd.mChannelsPerFrame)
let bps = max(1, Int(asbd.mBytesPerFrame) / max(1, ch))
let isFloat = (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0
logLine("tap format: \(Int(asbd.mSampleRate)) Hz, \(ch) ch, \(asbd.mBitsPerChannel) bits, \(asbd.mBytesPerFrame) B/frame, float=\(isFloat ? 1 : 0)")

var aggID = AudioObjectID(kAudioObjectUnknown)
let aggStatus = tap_create_aggregate(tapID, &aggID)
guard aggStatus == noErr else {
    logLine("FATAL: aggregate device creation failed: \(osStatusName(aggStatus))")
    _ = tap_destroy(tapID); exit(5)
}
logLine("aggregate device created: \(aggID)")

let sink: SampleSink
if streamMode {
    sink = StdoutSink()
} else {
    guard let w = WavWriter(path: outPath, sampleRate: 16000) else {
        logLine("FATAL: cannot create \(outPath)"); exit(6)
    }
    sink = w
}
let state = CaptureState(srcRate: asbd.mSampleRate, channels: ch, bytesPerSample: bps, isFloat: isFloat, writer: sink)
let box = Unmanaged.passRetained(state).toOpaque()

// Microphone: read the default input device into the right channel. A failure
// here is not fatal - the meeting still works, just without your own voice.
var micDevice = AudioObjectID(kAudioObjectUnknown)
var micProc: UnsafeMutableRawPointer?
var micStateBox: UnsafeMutableRawPointer?
if useMic {
    if mic_default_device(&micDevice) == noErr, micDevice != kAudioObjectUnknown {
        var micASBD = AudioStreamBasicDescription()
        if mic_read_format(micDevice, &micASBD) > 0 {
            let mch = Int(micASBD.mChannelsPerFrame)
            let mbps = max(1, Int(micASBD.mBytesPerFrame) / max(1, mch))
            let mfloat = (micASBD.mFormatFlags & kAudioFormatFlagIsFloat) != 0
            logLine("mic device \(micDevice): \(Int(micASBD.mSampleRate)) Hz, \(mch) ch, float=\(mfloat ? 1 : 0)")
            let micState = MicState(srcRate: micASBD.mSampleRate, channels: mch,
                                    bytesPerSample: mbps, isFloat: mfloat)
            state.mic = micState
            let mbox = Unmanaged.passRetained(micState).toOpaque()
            micStateBox = mbox
            // Swift closures cannot cross into CoreAudio: letting it _Block_copy
            // one crashed with SIGBUS inside Block_copy. So the block is built in
            // tap_helper.m and Swift only supplies a C function pointer.
            logLine("creating mic IOProc...")
            var proc: UnsafeMutableRawPointer?
            let cs = mic_create_ioproc(micDevice, mbox, micFrameHandler, &proc)
            logLine("mic IOProc cs=\(cs) proc=\(proc != nil)")
            if cs == noErr, proc != nil {
                micProc = proc
                if mic_start(micDevice, proc!) == noErr {
                    logLine("microphone capture started (right channel)")
                } else {
                    logLine("warning: microphone did not start; continuing without it")
                    state.mic = nil
                }
            } else {
                logLine("warning: microphone IOProc failed (\(osStatusName(cs))); continuing without it")
                state.mic = nil
            }
        } else {
            logLine("warning: cannot read microphone format; continuing without it")
        }
    } else {
        logLine("warning: no default input device; continuing without mic")
    }
}

// IOProc: derive frame count from the buffer list byte size.
let ioBlock: AudioDeviceIOBlock = { _, inInputData, inInputTime, _, _ in
    let s = Unmanaged<CaptureState>.fromOpaque(box).takeUnretainedValue()
    let abl = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inInputData))
    guard abl.count > 0, abl[0].mDataByteSize > 0 else { return }
    let bytesPerFrame = max(1, Int(s.channels) * s.bytesPerSample)
    let frames = Int(abl[0].mDataByteSize) / bytesPerFrame
    s.consume(inInputData, frameCount: frames)
}

var procID: AudioDeviceIOProcID?
let ps = AudioDeviceCreateIOProcIDWithBlock(&procID, aggID, nil, ioBlock)
guard ps == noErr, let pid = procID else {
    logLine("FATAL: AudioDeviceCreateIOProcIDWithBlock failed: \(osStatusName(ps))"); exit(7)
}
let ss = AudioDeviceStart(aggID, pid)
guard ss == noErr else {
    logLine("FATAL: AudioDeviceStart failed: \(osStatusName(ss))"); exit(8)
}

if streamMode {
    // Run until SIGTERM/SIGINT; the reader closes the pipe and we exit.
    logLine("streaming PCM16 16kHz \(useMic && state.mic != nil ? "stereo (L=others R=mic)" : "mono") on stdout — send SIGTERM to stop")
    signal(SIGTERM) { _ in exit(0) }
    signal(SIGINT) { _ in exit(0) }
    signal(SIGPIPE, SIG_IGN)
    while true {
        RunLoop.current.run(until: Date().addingTimeInterval(0.5))
    }
} else {
    logLine("capturing for \(Int(seconds))s — play audio through the speakers now...")
    let deadline = Date().addingTimeInterval(seconds)
    while Date() < deadline {
        RunLoop.current.run(until: Date().addingTimeInterval(0.25))
    }
}

_ = AudioDeviceStop(aggID, pid)
AudioDeviceDestroyIOProcID(aggID, pid)
AudioHardwareDestroyAggregateDevice(aggID)
_ = tap_destroy(tapID)
if let dev = micProc != nil ? micDevice : nil, let proc = micProc {
    _ = mic_stop(dev, proc)
    _ = mic_destroy_ioproc(dev, proc)
}
sink.finish()

logLine("captured \(state.frames) frames -> \(state.samplesOut) samples @16k, peak=\(state.peak), duration=\(Double(state.samplesOut) / 16000.0)s")
if state.peak < 0.001 {
    logLine("WARNING: captured audio is (near) silent. Check that audio played during capture")
    logLine("and that this terminal has 'Screen & System Audio Recording' permission.")
    exit(9)
}
logLine("OK")