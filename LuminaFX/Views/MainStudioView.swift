import SwiftUI
import PhotosUI
import UniformTypeIdentifiers

/// Disk-backed Transferable representation so large 4K videos are cloned on APFS disk with zero RAM spike
struct VideoDiskTransferable: Transferable {
    let url: URL

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(contentType: .movie) { item in
            SentTransferredFile(item.url)
        } importing: { received in
            let ext = received.file.pathExtension.isEmpty ? "mov" : received.file.pathExtension
            let dest = FileManager.default.temporaryDirectory
                .appendingPathComponent("LuminaImport_\(UUID().uuidString).\(ext)")
            try? FileManager.default.removeItem(at: dest)
            try FileManager.default.copyItem(at: received.file, to: dest)
            return Self(url: dest)
        }
    }
}

struct MainStudioView: View {
    @StateObject private var playback = PreviewPlaybackController()
    @State private var config = ProcessingConfig()

    // Source media state
    @State private var currentVideoURL: URL? = nil
    @State private var selectedPhotoItem: PhotosPickerItem? = nil
    @State private var isShowingFileImporter: Bool = false
    @State private var isLoadingMedia: Bool = false

    // Live Split Before/After Comparison
    @State private var enableSplitCompare: Bool = false
    @State private var splitWipeX: Float = 0.5

    // Export state
    @State private var exportEngine = VideoExportEngine()
    @State private var isShowingExportSheet: Bool = false
    @State private var isExporting: Bool = false
    @State private var exportTelemetry = ExportTelemetry()
    @State private var exportedVideoURL: URL? = nil
    @State private var exportErrorMessage: String? = nil

    var body: some View {
        VStack(spacing: 0) {
            studioTopToolbar

            Divider().background(Color.white.opacity(0.12))

            GeometryReader { geo in
                let isLandscapeWide = geo.size.width >= 760
                if isLandscapeWide {
                    HStack(spacing: 0) {
                        previewStage
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                        Divider().background(Color.white.opacity(0.12))
                        ControlInspectorView(config: $config) {
                            playback.requestRedraw()
                        }
                        .frame(width: min(max(geo.size.width * 0.34, 340), 420))
                    }
                } else {
                    VStack(spacing: 0) {
                        previewStage
                            .frame(height: geo.size.height * 0.48)
                        Divider().background(Color.white.opacity(0.12))
                        ControlInspectorView(config: $config) {
                            playback.requestRedraw()
                        }
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    }
                }
            }
        }
        .background(Color(red: 0.05, green: 0.06, blue: 0.08).ignoresSafeArea())
        .preferredColorScheme(.dark)
        .onChange(of: selectedPhotoItem) { _, newItem in
            guard let item = newItem else { return }
            loadFromPhotosPicker(item: item)
        }
        .fileImporter(
            isPresented: $isShowingFileImporter,
            allowedContentTypes: [.movie, .mpeg4Movie, .quickTimeMovie],
            allowsMultipleSelection: false
        ) { result in
            handleFileImport(result: result)
        }
        .sheet(isPresented: $isShowingExportSheet) {
            ExportProgressSheet(
                telemetry: exportTelemetry,
                isExporting: isExporting,
                exportedURL: exportedVideoURL,
                errorMessage: exportErrorMessage,
                onCancel: {
                    exportEngine.cancel()
                },
                onClose: {
                    isShowingExportSheet = false
                }
            )
        }
    }

    // MARK: - Top Studio Header & Media / Export Actions

    private var studioTopToolbar: some View {
        HStack(spacing: 12) {
            // App Branding + Active Neural / HDR Badges
            HStack(spacing: 8) {
                Image(systemName: "wand.and.rays")
                    .font(.system(size: 18, weight: .bold))
                    .foregroundStyle(
                        LinearGradient(colors: [.cyan, .orange], startPoint: .topLeading, endPoint: .bottomTrailing)
                    )
                VStack(alignment: .leading, spacing: 1) {
                    Text("LuminaFX Studio")
                        .font(.system(size: 15, weight: .bold))
                        .foregroundStyle(.white)
                    Text("On-Device AI Relight · RIFE · FSR · 10-bit HDR")
                        .font(.system(size: 10, weight: .medium))
                        .foregroundStyle(.secondary)
                }
            }

            Spacer()

            // Live Hardware Status Pill
            HStack(spacing: 10) {
                Label(
                    String(format: "EDR %.1fx", max(playback.edrHeadroomRatio, 1.0)),
                    systemImage: "sparkles.tv"
                )
                .foregroundStyle(config.hdrTransferMode.isHDR ? .orange : .secondary)

                Label(
                    String(format: "%.0f MB", playback.liveMemoryMB),
                    systemImage: "memorychip"
                )
                .foregroundStyle(.cyan)
            }
            .font(.system(size: 11, weight: .semibold, design: .monospaced))
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(Capsule().fill(Color.white.opacity(0.06)))

            // Import Buttons
            PhotosPicker(selection: $selectedPhotoItem, matching: .videos) {
                Label("相簿匯入", systemImage: "photo.on.rectangle")
                    .font(.system(size: 13, weight: .semibold))
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(RoundedRectangle(cornerRadius: 8).fill(Color.white.opacity(0.10)))
                    .foregroundStyle(.white)
            }

            Button {
                isShowingFileImporter = true
            } label: {
                Label("檔案", systemImage: "folder")
                    .font(.system(size: 13, weight: .semibold))
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(RoundedRectangle(cornerRadius: 8).fill(Color.white.opacity(0.10)))
                    .foregroundStyle(.white)
            }

            // Export 10-bit HDR + RIFE + FSR Button
            Button {
                startExport()
            } label: {
                Label("算圖匯出", systemImage: "bolt.horizontal.circle.fill")
                    .font(.system(size: 13, weight: .bold))
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                    .background(
                        RoundedRectangle(cornerRadius: 8)
                            .fill(currentVideoURL != nil ? Color.cyan : Color.gray.opacity(0.3))
                    )
                    .foregroundStyle(currentVideoURL != nil ? .black : .gray)
            }
            .disabled(currentVideoURL == nil || isExporting)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(Color(red: 0.07, green: 0.08, blue: 0.10))
    }

    // MARK: - Center EDR HDR Preview Canvas + Transport Controls

    private var previewStage: some View {
        VStack(spacing: 0) {
            ZStack {
                EDRMetalPreviewView(
                    controller: playback,
                    config: config,
                    enableSplitCompare: enableSplitCompare,
                    splitWipeX: splitWipeX
                )
                .frame(maxWidth: .infinity, maxHeight: .infinity)

                // Empty State Welcome Card
                if currentVideoURL == nil && !isLoadingMedia {
                    emptyWelcomeOverlay
                }

                if isLoadingMedia {
                    ProgressView("載入影片與初始化 Metal 10-bit 管線...")
                        .padding(20)
                        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
                }

                // Interactive Split-Wipe Drag Overlay when Comparison Mode is active
                if currentVideoURL != nil && enableSplitCompare {
                    GeometryReader { g in
                        Color.clear
                            .contentShape(Rectangle())
                            .gesture(
                                DragGesture(minimumDistance: 0)
                                    .onChanged { drag in
                                        splitWipeX = Float(min(max(drag.location.x / max(g.size.width, 1), 0.05), 0.95))
                                        playback.requestRedraw()
                                    }
                            )
                    }
                }

                // Top-left Source & Pipeline Status Overlay Badge
                if currentVideoURL != nil {
                    VStack {
                        HStack {
                            Text("\(playback.videoResolutionText)  →  \(config.enableFSR ? config.fsrScale.rawValue : "1.0x") · \(config.rifeMode.rawValue) · \(config.hdrTransferMode.rawValue)")
                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 5)
                                .background(.black.opacity(0.62), in: Capsule())
                                .foregroundStyle(.white.opacity(0.9))
                            Spacer()
                        }
                        .padding(12)
                        Spacer()
                    }
                    .allowsHitTesting(false)
                }
            }

            // Bottom Timeline & Before/After Split Transport Bar
            if currentVideoURL != nil {
                Divider().background(Color.white.opacity(0.10))
                transportBar
            }
        }
        .background(Color(red: 0.04, green: 0.04, blue: 0.05))
    }

    private var emptyWelcomeOverlay: some View {
        VStack(spacing: 16) {
            Image(systemName: "sparkles.tv.fill")
                .font(.system(size: 46))
                .foregroundStyle(LinearGradient(colors: [.cyan, .orange], startPoint: .topLeading, endPoint: .bottomTrailing))

            Text("LuminaFX 純本機 AI 光影與超分工作站")
                .font(.system(size: 20, weight: .bold))
                .foregroundStyle(.white)

            Text("整合 CoreML Depth Anything V2 3D 重打光、SSR 螢幕空間反射、體積光束、\nPractical-RIFE v4.25 補幀、AMD FSR 1.0 超解析度與 10-bit HEVC HDR 管線")
                .font(.system(size: 13))
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)

            HStack(spacing: 14) {
                PhotosPicker(selection: $selectedPhotoItem, matching: .videos) {
                    Label("從 iPad 相簿選擇影片", systemImage: "photo.fill.on.rectangle.fill")
                        .font(.system(size: 14, weight: .bold))
                        .padding(.horizontal, 18)
                        .padding(.vertical, 12)
                        .background(RoundedRectangle(cornerRadius: 10).fill(Color.cyan))
                        .foregroundStyle(.black)
                }

                Button {
                    loadBuiltInDemoClip()
                } label: {
                    Label("載入內建 3D 光影測試短片", systemImage: "wand.and.stars")
                        .font(.system(size: 14, weight: .semibold))
                        .padding(.horizontal, 18)
                        .padding(.vertical, 12)
                        .background(RoundedRectangle(cornerRadius: 10).fill(Color.white.opacity(0.12)))
                        .foregroundStyle(.white)
                }
            }
            .padding(.top, 6)
        }
        .padding(28)
        .background(
            RoundedRectangle(cornerRadius: 18)
                .fill(Color(red: 0.09, green: 0.10, blue: 0.13).opacity(0.95))
                .overlay(RoundedRectangle(cornerRadius: 18).stroke(Color.white.opacity(0.12), lineWidth: 1))
        )
        .padding(24)
    }

    private var transportBar: some View {
        HStack(spacing: 14) {
            Button {
                playback.togglePlayPause()
            } label: {
                Image(systemName: playback.isPlaying ? "pause.fill" : "play.fill")
                    .font(.system(size: 16, weight: .bold))
                    .frame(width: 34, height: 34)
                    .background(Circle().fill(Color.cyan.opacity(0.2)))
                    .foregroundStyle(.cyan)
            }
            .buttonStyle(.plain)

            Text(formatSeconds(playback.currentTimeSeconds))
                .font(.system(size: 12, weight: .medium, design: .monospaced))
                .foregroundStyle(.white)

            Slider(
                value: Binding(
                    get: { playback.currentTimeSeconds },
                    set: { playback.seek(to: $0) }
                ),
                in: 0...max(playback.durationSeconds, 0.1)
            )
            .tint(.cyan)

            Text(formatSeconds(playback.durationSeconds))
                .font(.system(size: 12, weight: .medium, design: .monospaced))
                .foregroundStyle(.secondary)

            Divider().frame(height: 20).background(Color.white.opacity(0.15))

            Button {
                enableSplitCompare.toggle()
                playback.requestRedraw()
            } label: {
                Label("原片對比", systemImage: "square.split.2x1")
                    .font(.system(size: 12, weight: .semibold))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(
                        RoundedRectangle(cornerRadius: 7)
                            .fill(enableSplitCompare ? Color.orange.opacity(0.25) : Color.white.opacity(0.08))
                    )
                    .foregroundStyle(enableSplitCompare ? .orange : .white)
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(Color(red: 0.07, green: 0.08, blue: 0.10))
    }

    // MARK: - Media Import & Export Handlers

    private func loadFromPhotosPicker(item: PhotosPickerItem) {
        isLoadingMedia = true
        Task {
            do {
                if let movie = try await item.loadTransferable(type: VideoDiskTransferable.self) {
                    await openVideoURL(movie.url)
                }
            } catch {
                print("[MainStudioView] PhotosPicker load error: \(error.localizedDescription)")
            }
            await MainActor.run {
                isLoadingMedia = false
            }
        }
    }

    private func handleFileImport(result: Result<[URL], Error>) {
        guard case .success(let urls) = result, let pickedURL = urls.first else { return }
        isLoadingMedia = true
        Task {
            let scoped = pickedURL.startAccessingSecurityScopedResource()
            defer {
                if scoped { pickedURL.stopAccessingSecurityScopedResource() }
            }
            let ext = pickedURL.pathExtension.isEmpty ? "mov" : pickedURL.pathExtension
            let localCopy = FileManager.default.temporaryDirectory
                .appendingPathComponent("LuminaFiles_\(UUID().uuidString).\(ext)")
            try? FileManager.default.removeItem(at: localCopy)
            if (try? FileManager.default.copyItem(at: pickedURL, to: localCopy)) != nil {
                await openVideoURL(localCopy)
            } else {
                await openVideoURL(pickedURL)
            }
            await MainActor.run {
                isLoadingMedia = false
            }
        }
    }

    private func loadBuiltInDemoClip() {
        isLoadingMedia = true
        Task {
            if let demoURL = try? await DemoClipGenerator.generateDemoVideo() {
                await openVideoURL(demoURL)
            }
            await MainActor.run {
                isLoadingMedia = false
            }
        }
    }

    @MainActor
    private func openVideoURL(_ url: URL) async {
        currentVideoURL = url
        await playback.loadVideo(url: url)
    }

    private func startExport() {
        guard let srcURL = currentVideoURL else { return }
        playback.player.pause()
        playback.isPlaying = false

        exportedVideoURL = nil
        exportErrorMessage = nil
        exportTelemetry = ExportTelemetry()
        isExporting = true
        isShowingExportSheet = true

        let activeConfig = config
        Task {
            do {
                let outURL = try await exportEngine.exportVideo(sourceURL: srcURL, config: activeConfig) { snap in
                    Task { @MainActor in
                        self.exportTelemetry = snap
                    }
                }
                await MainActor.run {
                    self.exportedVideoURL = outURL
                    self.isExporting = false
                }
            } catch {
                await MainActor.run {
                    self.exportErrorMessage = error.localizedDescription
                    self.isExporting = false
                }
            }
        }
    }

    private func formatSeconds(_ s: Double) -> String {
        guard s.isFinite && s >= 0 else { return "00:00.0" }
        let mins = Int(s) / 60
        let secs = Int(s) % 60
        let tenths = Int((s - floor(s)) * 10)
        return String(format: "%02d:%02d.%d", mins, secs, tenths)
    }
}
