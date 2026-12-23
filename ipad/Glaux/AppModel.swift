import AVFoundation
import CoreML
import Observation
import QuartzCore
import UIKit

/// Which part of the M2 chip runs the model. Switch while it runs and compare the milliseconds.
enum Chip: String, CaseIterable, Identifiable {
    case neuralEngine, gpu, cpu

    var id: Self { self }

    var title: String {
        switch self {
        case .neuralEngine: "Neural Engine"
        case .gpu: "GPU"
        case .cpu: "CPU"
        }
    }

    var computeUnits: MLComputeUnits {
        switch self {
        case .neuralEngine: .cpuAndNeuralEngine
        case .gpu: .cpuAndGPU
        case .cpu: .cpuOnly
        }
    }
}

/// Everything the screen shows. Frames are classified on the camera's queue; results land here on the main thread.
@MainActor
@Observable
final class AppModel {
    /// Below this confidence, say "not sure". Same as --threshold on the Pi.
    static let threshold: Float = 0.6

    var label = "Starting…"
    var confidence: Float = 0
    var guesses: [Guess] = []
    var speed = ""
    var modelSummary = ""
    var cameraProblem: String?
    var modelProblem: String?
    var paused = false
    var chip: Chip = .neuralEngine {
        didSet {
            if chip != oldValue { loadModel() }
        }
    }

    @ObservationIgnored let camera = CameraFeed()
    @ObservationIgnored private let recognizer = Recognizer()
    @ObservationIgnored private var position: AVCaptureDevice.Position = .back
    @ObservationIgnored private var started = false
    @ObservationIgnored private var times: [Double] = []
    @ObservationIgnored private var windowStart = CACurrentMediaTime()

    func start() async {
        guard !started else { return }
        started = true
        UIApplication.shared.isIdleTimerDisabled = true   // keep the screen on while it watches

        guard await CameraFeed.askPermission() else {
            cameraProblem = "Glaux isn't allowed to use the camera. Turn it on in Settings → Apps → Glaux → Camera."
            return
        }
        let recognizer = recognizer
        camera.onFrame = { [weak self] frame in
            guard let reading = recognizer.classify(frame), let app = self else { return }
            Task { @MainActor in app.show(reading) }
        }
        camera.onPause = { [weak self] isPaused in
            guard let app = self else { return }
            Task { @MainActor in app.paused = isPaused }
        }
        loadModel()
        startCamera()
    }

    func flipCamera() {
        position = position == .back ? .front : .back
        let recognizer = recognizer
        camera.frameQueue.async { recognizer.forgetRecentFrames() }
        startCamera()
    }

    private func startCamera() {
        camera.start(position) { [weak self] in
            guard let app = self else { return }
            Task { @MainActor in
                app.cameraProblem = "No camera found. Run Glaux on the iPad itself: the Simulator has no camera."
            }
        }
    }

    /// Loads the model for the chosen chip, on the frame queue so it never swaps under a frame being classified.
    private func loadModel() {
        let recognizer = recognizer
        let units = chip.computeUnits
        speed = "Loading the model on the \(chip.title)…"
        camera.frameQueue.async { [weak self] in
            let result = Result { try recognizer.load(on: units) }
            guard let app = self else { return }
            Task { @MainActor in app.modelLoaded(result) }
        }
    }

    private func modelLoaded(_ result: Result<ModelInfo, any Error>) {
        switch result {
        case .success(let info):
            modelProblem = nil
            modelSummary = info.labels.joined(separator: " · ")
            if !info.trained.isEmpty {
                modelSummary += "    trained \(info.trained), exam \(info.examAccuracy)"
            }
        case .failure(let error):
            modelProblem = error.localizedDescription
            speed = ""
        }
        times = []
        windowStart = CACurrentMediaTime()
    }

    private func show(_ reading: Reading) {
        guard let top = reading.guesses.first else { return }
        guesses = reading.guesses
        confidence = top.confidence
        label = top.confidence >= Self.threshold ? top.label : "not sure"

        // Once a second: the median time per frame, and how many frames got classified
        times.append(reading.milliseconds)
        let now = CACurrentMediaTime()
        if now - windowStart >= 1 {
            let median = times.sorted()[times.count / 2]
            let fps = Double(times.count) / (now - windowStart)
            speed = "\(chip.title) · \(Int(median.rounded())) ms per frame · \(Int(fps.rounded())) frames/s"
            times = []
            windowStart = now
        }
    }
}
