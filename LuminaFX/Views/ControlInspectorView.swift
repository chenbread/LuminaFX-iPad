import SwiftUI

enum InspectorTab: String, CaseIterable, Identifiable {
    case lighting = "AI 光影"
    case rife = "RIFE 補幀"
    case fsr = "FSR 超分"
    case hdr = "10-bit HDR"

    var id: String { rawValue }

    var icon: String {
        switch self {
        case .lighting: return "sun.max.trianglebadge.exclamationmark"
        case .rife:     return "film.stack"
        case .fsr:      return "arrow.up.left.and.arrow.down.right"
        case .hdr:      return "sparkles.tv"
        }
    }
}

struct ControlInspectorView: View {
    @Binding var config: ProcessingConfig
    var onParameterChanged: () -> Void

    @State private var selectedTab: InspectorTab = .lighting

    var body: some View {
        VStack(spacing: 0) {
            // Top Quick Presets Bar
            presetsBar
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(Color(red: 0.09, green: 0.10, blue: 0.13))

            Divider().background(Color.white.opacity(0.1))

            // 4-Module Segmented Tab Selector
            HStack(spacing: 6) {
                ForEach(InspectorTab.allCases) { tab in
                    Button {
                        withAnimation(.easeInOut(duration: 0.18)) {
                            selectedTab = tab
                        }
                    } label: {
                        VStack(spacing: 4) {
                            Image(systemName: tab.icon)
                                .font(.system(size: 14, weight: .semibold))
                            Text(tab.rawValue)
                                .font(.system(size: 11, weight: .semibold))
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 8)
                        .background(
                            RoundedRectangle(cornerRadius: 8)
                                .fill(selectedTab == tab ? Color.cyan.opacity(0.22) : Color.white.opacity(0.04))
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 8)
                                .stroke(selectedTab == tab ? Color.cyan.opacity(0.7) : Color.clear, lineWidth: 1)
                        )
                        .foregroundStyle(selectedTab == tab ? Color.cyan : Color.white.opacity(0.72))
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(10)
            .background(Color(red: 0.07, green: 0.08, blue: 0.10))

            Divider().background(Color.white.opacity(0.1))

            // Scrollable Inspector Controls
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    switch selectedTab {
                    case .lighting:
                        lightingSection
                    case .rife:
                        rifeSection
                    case .fsr:
                        fsrSection
                    case .hdr:
                        hdrSection
                    }
                }
                .padding(14)
            }
        }
        .background(Color(red: 0.08, green: 0.09, blue: 0.11))
        .onChange(of: config) { _, _ in
            onParameterChanged()
        }
    }

    // MARK: - Quick Presets

    private var presetsBar: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("一鍵風格預設")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundStyle(.secondary)
                Spacer()
                Button("重置預設") {
                    config = ProcessingConfig()
                }
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.cyan)
            }

            HStack(spacing: 6) {
                presetButton(title: "電影光追 HDR", preset: .raytracedCinemaPreset)
                presetButton(title: "賽博霓虹 SSR", preset: .cyberpunkNeonHDRPreset)
                presetButton(title: "類 DLSS 120幀", preset: .dlssLikeEsports120Preset)
            }
        }
    }

    private func presetButton(title: String, preset: ProcessingConfig) -> some View {
        Button {
            config = preset
        } label: {
            Text(title)
                .font(.system(size: 11, weight: .semibold))
                .lineLimit(1)
                .minimumScaleFactor(0.8)
                .frame(maxWidth: .infinity)
                .padding(.vertical, 6)
                .padding(.horizontal, 6)
                .background(RoundedRectangle(cornerRadius: 7).fill(Color.white.opacity(0.08)))
                .foregroundStyle(.white)
        }
        .buttonStyle(.plain)
    }

    // MARK: - Tab 1: AI Depth Relighting + SSR + Volumetric God Rays + HDR Bloom

    private var lightingSection: some View {
        VStack(alignment: .leading, spacing: 14) {
            GroupBoxLabel(title: "檢視通道 (AI 深度 / 法線除錯)", icon: "eye")
            Picker("檢視模式", selection: $config.debugViewMode) {
                Text("最終渲染").tag(0)
                Text("AI 深度圖").tag(1)
                Text("3D 法線圖").tag(2)
            }
            .pickerStyle(.segmented)

            Divider().background(Color.white.opacity(0.12))

            Toggle(isOn: $config.enableAIRelight) {
                GroupBoxLabel(title: "AI 3D 虛擬重打光 (Relight)", icon: "lightbulb.max.fill")
            }
            .tint(.cyan)

            if config.enableAIRelight {
                // Interactive 2D Light Position Pad
                VirtualLightPad(posX: $config.lightPositionX, posY: $config.lightPositionY)
                    .frame(height: 130)

                ParamSlider(title: "光源高度 (Z 軸角度)", value: $config.lightElevationZ, range: 0.1...1.5, format: "%.2f")
                ParamSlider(title: "主光強度 (HDR Stops)", value: $config.lightIntensity, range: 0.2...3.0, format: "%.2f")
                ParamSlider(title: "色溫 (Kelvin)", value: $config.lightTemperatureK, range: 2500...9500, format: "%.0f K")
                ParamSlider(title: "GGX 鏡面高光", value: $config.specularStrength, range: 0.0...2.0, format: "%.2f")
                ParamSlider(title: "材質粗糙度 (Roughness)", value: $config.surfaceRoughness, range: 0.08...0.95, format: "%.2f")
                ParamSlider(title: "光線追蹤接觸陰影", value: $config.shadowStrength, range: 0.0...1.0, format: "%.2f")
                ParamSlider(title: "環境補光 (Ambient)", value: $config.ambientFill, range: 0.15...1.0, format: "%.2f")
                ParamSlider(title: "3D 法線立體度", value: $config.normalStrength, range: 0.5...5.0, format: "%.1f")
            }

            Divider().background(Color.white.opacity(0.12))

            Toggle(isOn: $config.enableSSR) {
                GroupBoxLabel(title: "螢幕空間反射 (SSR 擬真反射)", icon: "sparkles.rectangle.stack")
            }
            .tint(.cyan)

            if config.enableSSR {
                ParamSlider(title: "SSR 反射強度", value: $config.ssrIntensity, range: 0.05...0.85, format: "%.2f")
            }

            ParamSlider(title: "深度空氣透視霧氣", value: $config.depthFogStrength, range: 0.0...0.60, format: "%.2f")

            Divider().background(Color.white.opacity(0.12))

            Toggle(isOn: $config.enableVolumetricRays) {
                GroupBoxLabel(title: "體積光 (丁達爾光束 God Rays)", icon: "sun.haze.fill")
            }
            .tint(.cyan)

            if config.enableVolumetricRays {
                ParamSlider(title: "光束強度", value: $config.volumetricRayIntensity, range: 0.05...1.20, format: "%.2f")
                ParamSlider(title: "光束衰減率", value: $config.volumetricRayDecay, range: 0.85...0.98, format: "%.2f")
            }

            Divider().background(Color.white.opacity(0.12))

            Toggle(isOn: $config.enableHDRBloom) {
                GroupBoxLabel(title: "FP16 線性 HDR 泛光 (Bloom)", icon: "aqi.medium")
            }
            .tint(.cyan)

            if config.enableHDRBloom {
                ParamSlider(title: "泛光門檻 (Threshold)", value: $config.bloomThreshold, range: 0.40...2.00, format: "%.2f")
                ParamSlider(title: "泛光強度", value: $config.bloomIntensity, range: 0.05...1.00, format: "%.2f")
            }

            ParamSlider(title: "時間軸防閃爍平滑 (EMA)", value: $config.temporalDepthSmoothing, range: 0.0...0.88, format: "%.2f")
        }
    }

    // MARK: - Tab 2: RIFE v4.25 AI Frame Interpolation

    private var rifeSection: some View {
        VStack(alignment: .leading, spacing: 14) {
            GroupBoxLabel(title: "RIFE v4.25 (IFNet_HDv3) 補幀倍率", icon: "film.stack.fill")

            ForEach(RIFEMode.allCases) { mode in
                Button {
                    config.rifeMode = mode
                } label: {
                    HStack {
                        Image(systemName: config.rifeMode == mode ? "checkmark.circle.fill" : "circle")
                            .foregroundStyle(config.rifeMode == mode ? .cyan : .secondary)
                        Text(mode.rawValue)
                            .font(.system(size: 13, weight: .medium))
                        Spacer()
                    }
                    .padding(10)
                    .background(
                        RoundedRectangle(cornerRadius: 8)
                            .fill(config.rifeMode == mode ? Color.cyan.opacity(0.15) : Color.white.opacity(0.04))
                    )
                }
                .buttonStyle(.plain)
            }

            Divider().background(Color.white.opacity(0.12))

            ParamSlider(
                title: "轉場防果凍門檻 (Scene-Cut)",
                value: $config.sceneCutThreshold,
                range: 0.10...0.45,
                format: "%.2f"
            )

            InfoBanner(
                text: "採用 Practical-RIFE v4.25 CoreML 雙向光流與遮擋遮罩模型，並在 Metal 中直接對全解析度 RGBA16Float 線性 HDR 影格進行扭曲融合，完整保留 >1000 nits 高光不裁切，同時支援 VFR 變動幀率音訊同步。"
            )
        }
    }

    // MARK: - Tab 3: AMD FidelityFX Super Resolution 1.0 (EASU + RCAS)

    private var fsrSection: some View {
        VStack(alignment: .leading, spacing: 14) {
            Toggle(isOn: $config.enableFSR) {
                GroupBoxLabel(title: "啟用 AMD FSR 1.0 超解析度", icon: "viewfinder.rectangular")
            }
            .tint(.cyan)

            if config.enableFSR {
                Text("EASU 邊緣自適應放大倍率 (最高鎖定 4K UHD)")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(.secondary)

                ForEach(FSRScaleMode.allCases) { scaleMode in
                    Button {
                        config.fsrScale = scaleMode
                    } label: {
                        HStack {
                            Image(systemName: config.fsrScale == scaleMode ? "largecircle.fill.circle" : "circle")
                                .foregroundStyle(config.fsrScale == scaleMode ? .cyan : .secondary)
                            Text(scaleMode.rawValue)
                                .font(.system(size: 13, weight: .medium))
                            Spacer()
                        }
                        .padding(10)
                        .background(
                            RoundedRectangle(cornerRadius: 8)
                                .fill(config.fsrScale == scaleMode ? Color.cyan.opacity(0.15) : Color.white.opacity(0.04))
                        )
                    }
                    .buttonStyle(.plain)
                }

                Divider().background(Color.white.opacity(0.12))

                ParamSlider(
                    title: "RCAS 銳化衰減 (數值越小越銳利)",
                    value: $config.fsrRcasSharpnessStops,
                    range: 0.0...1.6,
                    format: "%.2f stops"
                )

                Toggle("RCAS 高頻噪點抑制 (Denoise)", isOn: $config.fsrDenoise)
                    .font(.system(size: 13, weight: .medium))
                    .tint(.cyan)
            }

            InfoBanner(
                text: "原生 Metal Compute 雙階段實作：Pass 1 (EASU) 透過 12-tap 方向性 Lanczos2 核與四鄰域防振鈴夾制消除鋸齒；Pass 2 (RCAS) 依局部 HDR 對比度動態計算無裁切銳化權重。"
            )
        }
    }

    // MARK: - Tab 4: 10-bit HDR Mastering & Inverse Tone Mapping

    private var hdrSection: some View {
        VStack(alignment: .leading, spacing: 14) {
            GroupBoxLabel(title: "10-bit 輸出色域與傳輸曲線", icon: "sparkles.tv.fill")

            ForEach(HDRTransferMode.allCases) { mode in
                Button {
                    config.hdrTransferMode = mode
                } label: {
                    HStack {
                        Image(systemName: config.hdrTransferMode == mode ? "checkmark.circle.fill" : "circle")
                            .foregroundStyle(config.hdrTransferMode == mode ? .orange : .secondary)
                        Text(mode.rawValue)
                            .font(.system(size: 13, weight: .medium))
                        Spacer()
                    }
                    .padding(10)
                    .background(
                        RoundedRectangle(cornerRadius: 8)
                            .fill(config.hdrTransferMode == mode ? Color.orange.opacity(0.18) : Color.white.opacity(0.04))
                    )
                }
                .buttonStyle(.plain)
            }

            if config.hdrTransferMode.isHDR {
                Toggle("SDR 轉 HDR 逆色調映射 (ITM)", isOn: $config.enableSDRToHDRITM)
                    .font(.system(size: 13, weight: .medium))
                    .tint(.orange)

                ParamSlider(
                    title: "HDR 目標峰值亮度",
                    value: $config.hdrPeakNits,
                    range: 400...1600,
                    format: "%.0f nits"
                )
            }

            Divider().background(Color.white.opacity(0.12))

            GroupBoxLabel(title: "Rec.2020 線性母帶調色", icon: "slider.horizontal.below.sun.max")
            ParamSlider(title: "曝光補償 (EV)", value: $config.exposureEV, range: -1.5...1.5, format: "%+.2f EV")
            ParamSlider(title: "線性對比度", value: $config.contrast, range: 0.75...1.40, format: "%.2f")
            ParamSlider(title: "廣色域飽和度", value: $config.saturation, range: 0.50...1.50, format: "%.2f")

            InfoBanner(
                text: "全程以 RGBA16Float 線性 Rec.2020 運算，預覽畫面啟用 iPadOS CAMetalLayer EDR 高動態範圍；匯出採用 VideoToolbox 硬體 HEVC Main10 10-bit 編碼並寫入標準 BT.2100 NCLC 色彩標籤。"
            )
        }
    }
}

// MARK: - Reusable Studio Subcomponents

private struct GroupBoxLabel: View {
    let title: String
    let icon: String

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: icon)
                .foregroundStyle(.cyan)
                .font(.system(size: 13, weight: .semibold))
            Text(title)
                .font(.system(size: 13, weight: .bold))
                .foregroundStyle(.white)
        }
    }
}

private struct ParamSlider: View {
    let title: String
    @Binding var value: Float
    let range: ClosedRange<Float>
    let format: String

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(Color.white.opacity(0.85))
                Spacer()
                Text(String(format: format, value))
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                    .foregroundStyle(.cyan)
            }
            Slider(value: $value, in: range)
                .tint(.cyan)
        }
    }
}

private struct InfoBanner: View {
    let text: String
    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: "cpu.fill")
                .foregroundStyle(.cyan)
                .font(.system(size: 13))
                .padding(.top, 2)
            Text(text)
                .font(.system(size: 11))
                .foregroundStyle(Color.white.opacity(0.68))
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.white.opacity(0.04)))
    }
}

/// Interactive 2D XY Pad for positioning the 3D Virtual Light over the scene
private struct VirtualLightPad: View {
    @Binding var posX: Float
    @Binding var posY: Float

    var body: some View {
        GeometryReader { geo in
            let w = max(geo.size.width, 1)
            let h = max(geo.size.height, 1)
            let handleX = CGFloat(posX) * w
            let handleY = CGFloat(posY) * h

            ZStack {
                RoundedRectangle(cornerRadius: 10)
                    .fill(
                        RadialGradient(
                            colors: [Color.orange.opacity(0.32), Color(red: 0.05, green: 0.06, blue: 0.08)],
                            center: UnitPoint(x: CGFloat(posX), y: CGFloat(posY)),
                            startRadius: 4,
                            endRadius: max(w, h) * 0.75
                        )
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 10)
                            .stroke(Color.white.opacity(0.14), lineWidth: 1)
                    )

                // Grid hairlines
                Path { path in
                    path.move(to: CGPoint(x: w * 0.5, y: 0))
                    path.addLine(to: CGPoint(x: w * 0.5, y: h))
                    path.move(to: CGPoint(x: 0, y: h * 0.5))
                    path.addLine(to: CGPoint(x: w, y: h * 0.5))
                }
                .stroke(Color.white.opacity(0.08), style: StrokeStyle(lineWidth: 1, dash: [4, 4]))

                Text("拖曳調整 3D 虛擬光源位置")
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(Color.white.opacity(0.45))
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomTrailing)
                    .padding(8)

                Circle()
                    .fill(Color.yellow)
                    .frame(width: 22, height: 22)
                    .shadow(color: .orange, radius: 8)
                    .overlay(Circle().stroke(Color.white, lineWidth: 2))
                    .position(x: handleX, y: handleY)
            }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { g in
                        posX = Float(min(max(g.location.x / w, 0.02), 0.98))
                        posY = Float(min(max(g.location.y / h, 0.02), 0.98))
                    }
            )
        }
    }
}
