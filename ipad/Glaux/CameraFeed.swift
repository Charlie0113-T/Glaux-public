import AVFoundation
import UIKit

/// The iPad camera: a live preview on screen, and every frame handed to `onFrame` on a background queue.
final class CameraFeed: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    let session = AVCaptureSession()
    /// Frames arrive here one at a time. While one is being classified, newer ones are dropped, so it never falls behind.
    let frameQueue = DispatchQueue(label: "Glaux.frames")

    var onFrame: (@Sendable (CVPixelBuffer) -> Void)?
    var onPause: (@Sendable (Bool) -> Void)?

    private let sessionQueue = DispatchQueue(label: "Glaux.session")
    private let output = AVCaptureVideoDataOutput()
    private var input: AVCaptureDeviceInput?
    private weak var previewLayer: AVCaptureVideoPreviewLayer?
    private var rotation: AVCaptureDevice.RotationCoordinator?
    private var rotationObservers: [NSKeyValueObservation] = []
    private var pauseObserver: NSKeyValueObservation?

    static func askPermission() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: return true
        case .notDetermined: return await AVCaptureDevice.requestAccess(for: .video)
        default: return false
        }
    }

    /// Called once by CameraPreview, before the camera starts.
    func attach(_ layer: AVCaptureVideoPreviewLayer) {
        previewLayer = layer
    }

    /// Starts the back or front camera. Calling it again switches cameras.
    func start(_ position: AVCaptureDevice.Position, failed: @escaping @Sendable () -> Void) {
        sessionQueue.async { [self] in
            session.beginConfiguration()
            if let input {
                session.removeInput(input)
                self.input = nil
            }
            guard let device = Self.camera(at: position),
                  let newInput = try? AVCaptureDeviceInput(device: device),
                  session.canAddInput(newInput) else {
                session.commitConfiguration()
                failed()
                return
            }
            session.addInput(newInput)
            input = newInput
            // 16:9 frames. The model only sees the centre square, which CameraPreview outlines.
            if session.canSetSessionPreset(.hd1920x1080) {
                session.sessionPreset = .hd1920x1080
            } else if session.canSetSessionPreset(.hd1280x720) {
                session.sessionPreset = .hd1280x720
            }
            if !session.outputs.contains(output) {
                output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
                output.alwaysDiscardsLateVideoFrames = true
                output.setSampleBufferDelegate(self, queue: frameQueue)
                if session.canAddOutput(output) {
                    session.addOutput(output)
                }
            }
            session.commitConfiguration()

            DispatchQueue.main.async { self.keepUpright(device) }
            if !session.isRunning {
                session.startRunning()
            }
        }
        if pauseObserver == nil {
            // Paused when another app needs the camera, or when Glaux shares the screen in some multitasking layouts
            pauseObserver = session.observe(\.isInterrupted, options: [.new]) { [weak self] session, _ in
                self?.onPause?(session.isInterrupted)
            }
        }
    }

    // MARK: - Frames

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let frame = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        onFrame?(frame)
    }

    // MARK: - Private

    private static func camera(at position: AVCaptureDevice.Position) -> AVCaptureDevice? {
        // The iPad Air's back camera is a wide-angle one; its front (Center Stage) camera is ultra wide.
        AVCaptureDevice.DiscoverySession(deviceTypes: [.builtInWideAngleCamera, .builtInUltraWideCamera],
                                         mediaType: .video, position: position).devices.first
    }

    /// Turns the preview and the frames the model gets so the world stays level however the iPad is held.
    /// A sideways frame would look nothing like the upright training photos.
    private func keepUpright(_ device: AVCaptureDevice) {
        guard let previewLayer else { return }
        let coordinator = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: previewLayer)
        rotation = coordinator
        let preview = coordinator.observe(\.videoRotationAngleForHorizonLevelPreview, options: [.initial, .new]) { [weak self] coordinator, _ in
            let angle = coordinator.videoRotationAngleForHorizonLevelPreview
            DispatchQueue.main.async {
                guard let connection = self?.previewLayer?.connection, connection.isVideoRotationAngleSupported(angle) else { return }
                connection.videoRotationAngle = angle
            }
        }
        let frames = coordinator.observe(\.videoRotationAngleForHorizonLevelCapture, options: [.initial, .new]) { [weak self] coordinator, _ in
            let angle = coordinator.videoRotationAngleForHorizonLevelCapture
            guard let self else { return }
            sessionQueue.async {
                guard let connection = self.output.connection(with: .video), connection.isVideoRotationAngleSupported(angle) else { return }
                connection.videoRotationAngle = angle
            }
        }
        rotationObservers = [preview, frames]
    }
}
