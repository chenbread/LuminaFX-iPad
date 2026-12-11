import SwiftUI
import AVKit

struct ExportProgressSheet: View {
    let telemetry: ExportTelemetry
    let isExporting: Bool
    let exportedURL: URL?
    let errorMessage: String?
    let onCancel: () -> Void
    let onClose: () -> Void

    @State private var saveToPhotosMessage: String? = nil
    @State private var isSavingToPhotos: Bool = false

    var body: some View {
        NavigationStack {
            VStack(spacing: 20) {
                if isExporting {
                    renderingView
                } else if let err = errorMessage {
                    errorView(message: err)
                } else if let outURL = exportedURL {
                    completedView(url: outURL)
                }
            }
            .padding(24)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color(red: 0.06, green: 0.07, blue: 0.09))
            .navigationTitle(isExporting ? "本機 AI + HDR 算圖匯出中" : "匯出結果")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    if !isExporting {
                        Button("完成") {
                            onClose()
                        }
                        .fontWeight(.semibold)
                    }
                }
            }
        }
        .preferredColorScheme(.dark)
        .interactiveDismissDisabled(isExporting)
    }

    private var renderingView: some View {
        VStack(spacing: 22) {
            Spacer()

            ZStack {
                Circle()
                    .stroke(Color.white.opacity(0.08), lineWidth: 10)
                    .frame(width: 132, height: 132)
                Circle()
                    .trim(from: 0, to: CGFloat(min(max(telemetry.progress, 0.0), 1.0)))
                    .stroke(
                        AngularGradient(colors: [.cyan, .blue, .orange, .cyan], center: .center),
                        style: StrokeStyle(lineWidth: 10, lineCap: .round)
                    )
                    .rotationEffect(.degrees(-90))
                    .frame(width: 132, height: 132)
                    .animation(.easeOut(duration: 0.2), value: telemetry.progress)

                VStack(spacing: 2) {
                    Text(String(format: "%.0f%%", telemetry.progress * 100.0))
                        .font(.system(size: 28, weight: .bold, design: .rounded))
                        .foregroundStyle(.white)
                    Text(String(format: "%.1f fps", telemetry.processingFPS))
                        .font(.system(size: 12, weight: .medium, design: .monospaced))
                        .foregroundStyle(.cyan)
                }
            }

            Text(telemetry.statusMessage)
                .font(.system(size: 15, weight: .semibold))
                .foregroundStyle(.white)
                .multilineTextAlignment(.center)

            if !telemetry.outputResolutionText.isEmpty {
                Text(telemetry.outputResolutionText)
                    .font(.system(size: 13, weight: .medium, design: .monospaced))
                    .foregroundStyle(.orange)
            }

            // Hardware & Memory Telemetry Grid (Point 4 Stability Verification)
            HStack(spacing: 12) {
                telemetryCard(
                    title: "已輸出影格",
                    value: "\(telemetry.processedOutputFrames) / ~\(max(telemetry.estimatedTotalOutputFrames, telemetry.processedOutputFrames))",
                    icon: "film.stack"
                )
                telemetryCard(
                    title: "本機記憶體占用",
                    value: String(format: "%.0f MB", telemetry.memoryFootprintMB),
                    icon: "memorychip"
                )
                telemetryCard(
                    title: "iPad 溫控狀態",
                    value: telemetry.thermalStateDescription,
                    icon: "thermometer.medium"
                )
            }

            Spacer()

            Button(role: .destructive) {
                onCancel()
            } label: {
                Label("中止渲染", systemImage: "xmark.circle.fill")
                    .font(.system(size: 14, weight: .bold))
                    .padding(.horizontal, 24)
                    .padding(.vertical, 12)
                    .background(RoundedRectangle(cornerRadius: 10).fill(Color.red.opacity(0.2)))
            }
        }
    }

    private func completedView(url: URL) -> some View {
        VStack(spacing: 16) {
            VideoPlayer(player: AVPlayer(url: url))
                .frame(minHeight: 240, maxHeight: 340)
                .clipShape(RoundedRectangle(cornerRadius: 12))
                .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.white.opacity(0.15), lineWidth: 1))

            HStack(spacing: 8) {
                Image(systemName: "checkmark.seal.fill")
                    .foregroundStyle(.green)
                Text("10-bit HEVC 影片渲染完成：\(telemetry.outputResolutionText)")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(.white)
            }

            if let msg = saveToPhotosMessage {
                Text(msg)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(.cyan)
            }

            HStack(spacing: 14) {
                Button {
                    isSavingToPhotos = true
                    Task {
                        do {
                            try await VideoExportEngine.saveToPhotoLibrary(videoURL: url)
                            await MainActor.run {
                                saveToPhotosMessage = "已成功寫入 iPad「照片」相簿（完整保留 HDR / 高幀率）！"
                                isSavingToPhotos = false
                            }
                        } catch {
                            await MainActor.run {
                                saveToPhotosMessage = error.localizedDescription
                                isSavingToPhotos = false
                            }
                        }
                    }
                } label: {
                    Label(isSavingToPhotos ? "儲存中..." : "存入 iPad 相簿", systemImage: "photo.badge.arrow.down")
                        .font(.system(size: 14, weight: .bold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 12)
                        .background(RoundedRectangle(cornerRadius: 10).fill(Color.cyan))
                        .foregroundStyle(.black)
                }
                .disabled(isSavingToPhotos)

                ShareLink(item: url) {
                    Label("分享 / 存入檔案", systemImage: "square.and.arrow.up")
                        .font(.system(size: 14, weight: .bold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 12)
                        .background(RoundedRectangle(cornerRadius: 10).fill(Color.white.opacity(0.14)))
                        .foregroundStyle(.white)
                }
            }
        }
    }

    private func errorView(message: String) -> some View {
        VStack(spacing: 16) {
            Spacer()
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.system(size: 44))
                .foregroundStyle(.orange)
            Text("渲染中斷")
                .font(.system(size: 18, weight: .bold))
            Text(message)
                .font(.system(size: 13))
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
            Spacer()
            Button("返回工作室") {
                onClose()
            }
            .buttonStyle(.borderedProminent)
        }
    }

    private func telemetryCard(title: String, value: String, icon: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 5) {
                Image(systemName: icon)
                    .font(.system(size: 11))
                    .foregroundStyle(.cyan)
                Text(title)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.secondary)
            }
            Text(value)
                .font(.system(size: 12, weight: .bold, design: .monospaced))
                .foregroundStyle(.white)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 10).fill(Color.white.opacity(0.05)))
    }
}
