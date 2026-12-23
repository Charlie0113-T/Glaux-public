import CoreML
import QuartzCore
import Vision

/// One guess: an object and how sure the model is, from 0 to 1.
struct Guess: Identifiable, Sendable {
    let label: String
    let confidence: Float
    var id: String { label }
}

/// What the model said about one camera frame.
struct Reading: Sendable {
    let guesses: [Guess]      // every object, most likely first, smoothed over recent frames
    let milliseconds: Double  // time for Vision to crop and shrink the frame, plus the model itself
}

/// What the app shows about the model file.
struct ModelInfo: Sendable {
    let labels: [String]
    let trained: String
    let examAccuracy: String
}

enum ModelError: LocalizedError {
    case missing

    var errorDescription: String? {
        "No model yet. Run Part 13 of the notebook in Colab, unzip glaux_ipad_model.zip on your Mac, "
            + "drag GlauxModel.mlpackage into the Glaux folder in Xcode, and press Run again."
    }
}

/// Runs the Core ML model on camera frames. Only ever used from the camera's frame queue, one frame at a time.
final class Recognizer: @unchecked Sendable {
    /// 0 = react to every frame instantly; closer to 1 = steadier but slower to change. Same idea as --smooth on the Pi.
    var smoothing: Float = 0.5

    private var request: VNCoreMLRequest?
    private var smoothed: [String: Float] = [:]

    /// Loads GlauxModel.mlpackage, which Xcode compiled into the app as GlauxModel.mlmodelc.
    func load(on units: MLComputeUnits) throws -> ModelInfo {
        guard let url = Bundle.main.url(forResource: "GlauxModel", withExtension: "mlmodelc") else {
            throw ModelError.missing
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = units
        let model = try MLModel(contentsOf: url, configuration: configuration)

        let request = VNCoreMLRequest(model: try VNCoreMLModel(for: model))
        // The centre square of the frame, shrunk to 224 × 224: what val_tf in the notebook and classify.py on the Pi do.
        // Dividing by 255, MEAN and STD happen inside the model (Part 13b).
        request.imageCropAndScaleOption = .centerCrop
        self.request = request
        smoothed = [:]

        let description = model.modelDescription
        let metadata = description.metadata[.creatorDefinedKey] as? [String: String] ?? [:]
        return ModelInfo(labels: description.classLabels as? [String] ?? [],
                         trained: metadata["trained"] ?? "",
                         examAccuracy: metadata["exam_accuracy"] ?? "")
    }

    func forgetRecentFrames() {
        smoothed = [:]
    }

    func classify(_ frame: CVPixelBuffer) -> Reading? {
        guard let request else { return nil }
        let start = CACurrentMediaTime()
        // The camera already turns its frames upright (CameraFeed), so the orientation is .up.
        let handler = VNImageRequestHandler(cvPixelBuffer: frame, orientation: .up, options: [:])
        do {
            try handler.perform([request])
        } catch {
            return nil
        }
        let milliseconds = (CACurrentMediaTime() - start) * 1000
        guard let results = request.results as? [VNClassificationObservation], !results.isEmpty else { return nil }

        // Average with recent frames so one blurry frame doesn't flip the answer
        for result in results {
            let before = smoothed[result.identifier] ?? result.confidence
            smoothed[result.identifier] = smoothing * before + (1 - smoothing) * result.confidence
        }
        let guesses = smoothed
            .map { Guess(label: $0.key, confidence: $0.value) }
            .sorted { $0.confidence > $1.confidence }
        return Reading(guesses: guesses, milliseconds: milliseconds)
    }
}
