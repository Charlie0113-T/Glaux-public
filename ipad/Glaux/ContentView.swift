import AVFoundation
import SwiftUI

struct ContentView: View {
    @State private var app = AppModel()

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            CameraPreview(camera: app.camera).ignoresSafeArea()
            ModelSquare().ignoresSafeArea()
            VStack {
                Spacer()
                ResultPanel(app: app)
            }
            .padding(20)
        }
        .preferredColorScheme(.dark)
        .statusBarHidden()
        .task { await app.start() }
    }
}

/// The camera's own preview layer, wrapped so SwiftUI can place it.
struct CameraPreview: UIViewRepresentable {
    let camera: CameraFeed

    final class LayerView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context: Context) -> LayerView {
        let view = LayerView()
        view.previewLayer.session = camera.session
        view.previewLayer.videoGravity = .resizeAspectFill   // fill the screen; the edges of the frame are cut off
        camera.attach(view.previewLayer)
        return view
    }

    func updateUIView(_ view: LayerView, context: Context) {}
}

/// The white square is what the model sees: the centre square of each frame, shrunk to 224 × 224.
/// Everything outside it is ignored, like the white square on the Pi's browser preview.
struct ModelSquare: View {
    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width, h = geo.size.height
            // Frames are 16:9 and fill the screen, so their short side is the larger of these two
            let side = max(min(w, h), max(w, h) * 9 / 16)
            let square = CGRect(x: (w - side) / 2, y: (h - side) / 2, width: side, height: side)
            ZStack {
                Path { path in
                    path.addRect(CGRect(x: 0, y: 0, width: w, height: h))
                    path.addRect(square)
                }
                .fill(Color.black.opacity(0.45), style: FillStyle(eoFill: true))
                Path { path in
                    path.addRect(square.insetBy(dx: 1, dy: 1))
                }
                .stroke(Color.white.opacity(0.9), lineWidth: 2)
            }
        }
        .allowsHitTesting(false)
    }
}

struct ResultPanel: View {
    @Bindable var app: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            if let problem = app.cameraProblem ?? app.modelProblem {
                Text(problem)
                    .font(.title3)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                HStack(alignment: .firstTextBaseline) {
                    Text(app.label)
                        .font(.system(size: 44, weight: .semibold))
                        .lineLimit(1)
                        .minimumScaleFactor(0.5)
                    Spacer()
                    Text(percent(app.confidence))
                        .font(.system(size: 34).monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                ForEach(app.guesses.prefix(3)) { guess in
                    GuessBar(guess: guess)
                }
                if app.paused {
                    Text("Camera paused. If another app shares the screen, make Glaux full screen.")
                        .font(.callout)
                }
                Text(app.speed)
                    .font(.footnote.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            HStack(spacing: 12) {
                Picker("Chip", selection: $app.chip) {
                    ForEach(Chip.allCases) { chip in
                        Text(chip.title).tag(chip)
                    }
                }
                .pickerStyle(.segmented)
                Button {
                    app.flipCamera()
                } label: {
                    Image(systemName: "arrow.triangle.2.circlepath.camera")
                        .font(.title3)
                        .frame(width: 44, height: 32)
                }
                .accessibilityLabel("Switch camera")
            }
            if !app.modelSummary.isEmpty {
                Text(app.modelSummary)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }
        }
        .padding(20)
        .frame(maxWidth: 560)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
    }
}

struct GuessBar: View {
    let guess: Guess

    var body: some View {
        HStack(spacing: 12) {
            Text(guess.label)
                .lineLimit(1)
                .frame(width: 150, alignment: .leading)
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Rectangle().fill(Color.white.opacity(0.15))
                    Rectangle().fill(Color.white)
                        .frame(width: geo.size.width * CGFloat(guess.confidence))
                }
            }
            .frame(height: 6)
            Text(percent(guess.confidence))
                .monospacedDigit()
                .frame(width: 52, alignment: .trailing)
        }
        .font(.callout)
        .animation(.easeOut(duration: 0.15), value: guess.confidence)
    }
}

private func percent(_ value: Float) -> String {
    "\(Int((value * 100).rounded()))%"
}
