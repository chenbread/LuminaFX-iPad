import Foundation
import CoreGraphics
import simd

/// Transfer function options for 10-bit HDR and SDR output
enum HDRTransferMode: String, CaseIterable, Identifiable, Codable {
    case hlg = "HLG (Rec.2100 10-bit)"
    case pq = "HDR10 PQ (ST.2084 10-bit)"
    case sdr = "SDR (Rec.709 ACES Filmic)"

    var id: String { rawValue }

    var isHDR: Bool {
        switch self {
        case .hlg, .pq: return true
        case .sdr: return false
        }
    }
}

/// AMD FSR 1.0 (EASU + RCAS) Upscaling Factor
enum FSRScaleMode: String, CaseIterable, Identifiable, Codable {
    case native1x = "1.0x (僅 RCAS 銳化)"
    case ultraQuality1_3x = "1.3x (Ultra Quality)"
    case quality1_5x = "1.5x (Quality)"
    case performance2x = "2.0x (4K 超解析度)"

    var id: String { rawValue }

    var multiplier: Double {
        switch self {
        case .native1x: return 1.0
        case .ultraQuality1_3x: return 1.3333
        case .quality1_5x: return 1.5
        case .performance2x: return 2.0
        }
    }
}

/// RIFE AI Frame Interpolation Multiplier
enum RIFEMode: String, CaseIterable, Identifiable, Codable {
    case off = "關閉 (原始幀率)"
    case x2 = "RIFE 2x (例如 30→60 fps)"
    case x4 = "RIFE 4x (例如 30→120 fps)"

    var id: String { rawValue }

    var factor: Int {
        switch self {
        case .off: return 1
        case .x2: return 2
        case .x4: return 4
        }
    }
}

/// Complete Studio Post-Processing Pipeline Configuration
struct ProcessingConfig: Equatable, Codable {
    // MARK: - 1. AI Depth & 3D Virtual Relighting (Point 2)
    var enableAIRelight: Bool = true
    /// Normalized 2D light direction / screen-space position (0...1, 0...1)
    var lightPositionX: Float = 0.28
    var lightPositionY: Float = 0.22
    /// Virtual light Z elevation (0.1 = grazing rim light, 1.5 = frontal key light)
    var lightElevationZ: Float = 0.72
    /// Light intensity in linear HDR stops
    var lightIntensity: Float = 1.45
    /// Ambient shadow fill ratio (prevents crushed blacks while enhancing 3D relief)
    var ambientFill: Float = 0.62
    /// Light color temperature in Kelvin (2500K warm sunset ... 9500K cool cyberpunk)
    var lightTemperatureK: Float = 5400.0
    /// GGX Specular highlight intensity
    var specularStrength: Float = 0.75
    /// Surface roughness (lower = sharper wet/metallic highlights)
    var surfaceRoughness: Float = 0.28
    /// Screen-space ray-marched contact shadow strength
    var shadowStrength: Float = 0.45
    /// Normal map surface relief strength derived from AI Depth
    var normalStrength: Float = 2.4

    // MARK: - 2. Screen-Space Reflections & Atmospheric Light (Point 2 + Point 4 Breakthrough)
    var enableSSR: Bool = true
    /// Glossy Screen-Space Ray-Marched Reflection intensity
    var ssrIntensity: Float = 0.38
    /// Depth-based atmospheric fog / aerial perspective
    var depthFogStrength: Float = 0.16
    /// Volumetric God Rays (Tyndall light shafts occluded by AI depth silhouettes)
    var enableVolumetricRays: Bool = true
    var volumetricRayIntensity: Float = 0.42
    var volumetricRayDecay: Float = 0.94
    /// Linear FP16 HDR Bloom / Glow
    var enableHDRBloom: Bool = true
    var bloomThreshold: Float = 0.95
    var bloomIntensity: Float = 0.36
    /// Temporal EMA depth anti-flicker stabilization weight
    var temporalDepthSmoothing: Float = 0.65
    /// Debug visualization mode: 0 = Final Output, 1 = AI Depth Map, 2 = 3D Normal Map
    var debugViewMode: Int = 0

    // MARK: - 3. RIFE AI Frame Interpolation
    var rifeMode: RIFEMode = .x2
    /// L1 luminance scene-cut threshold (skips interpolation across hard camera cuts to prevent morph artifacts)
    var sceneCutThreshold: Float = 0.24

    // MARK: - 4. AMD FSR 1.0 Super Resolution (EASU + RCAS)
    var enableFSR: Bool = true
    var fsrScale: FSRScaleMode = .quality1_5x
    /// RCAS sharpness attenuation in stops (0.0 = maximum sharpness, 2.0 = subtle sharpening)
    var fsrRcasSharpnessStops: Float = 0.35
    var fsrDenoise: Bool = true

    // MARK: - 5. 10-bit HDR & Inverse Tone Mapping Pipeline
    var hdrTransferMode: HDRTransferMode = .hlg
    /// Expand SDR videos into 10-bit Rec.2020 HDR headroom via smooth Inverse Tone Mapping
    var enableSDRToHDRITM: Bool = true
    /// Target peak luminance in nits (203 = SDR diffuse white, 1000 = iPad XDR / HLG reference, 1600 = Tandem OLED peak)
    var hdrPeakNits: Float = 1000.0
    /// Cinema contrast & saturation mastering in Rec.2020 linear space
    var exposureEV: Float = 0.0
    var contrast: Float = 1.06
    var saturation: Float = 1.08

    // MARK: - Helper: Convert Kelvin temperature to Linear RGB
    var lightColorLinearRGB: SIMD3<Float> {
        let temp = max(1500.0, min(15000.0, lightTemperatureK)) / 100.0
        var r: Float
        var g: Float
        var b: Float

        if temp <= 66.0 {
            r = 255.0
            g = 99.4708025861 * log(temp) - 161.1195681661
            if temp <= 19.0 {
                b = 0.0
            } else {
                b = 138.5177312231 * log(temp - 10.0) - 305.0447927307
            }
        } else {
            r = 329.698727446 * pow(temp - 60.0, -0.1332047592)
            g = 288.1221695283 * pow(temp - 60.0, -0.0755148492)
            b = 255.0
        }

        let srgb = SIMD3<Float>(
            max(0.0, min(1.0, r / 255.0)),
            max(0.0, min(1.0, g / 255.0)),
            max(0.0, min(1.0, b / 255.0))
        )
        // Approximate sRGB to linear
        return SIMD3<Float>(pow(srgb.x, 2.2), pow(srgb.y, 2.2), pow(srgb.z, 2.2))
    }

    // MARK: - Curated Presets
    static let raytracedCinemaPreset: ProcessingConfig = {
        var c = ProcessingConfig()
        c.enableAIRelight = true
        c.lightPositionX = 0.22
        c.lightPositionY = 0.18
        c.lightElevationZ = 0.65
        c.lightIntensity = 1.65
        c.lightTemperatureK = 4600
        c.specularStrength = 0.90
        c.surfaceRoughness = 0.22
        c.enableSSR = true
        c.ssrIntensity = 0.48
        c.enableVolumetricRays = true
        c.volumetricRayIntensity = 0.50
        c.enableHDRBloom = true
        c.bloomIntensity = 0.42
        c.rifeMode = .x2
        c.fsrScale = .performance2x
        c.fsrRcasSharpnessStops = 0.28
        c.hdrTransferMode = .hlg
        c.hdrPeakNits = 1000
        return c
    }()

    static let cyberpunkNeonHDRPreset: ProcessingConfig = {
        var c = ProcessingConfig()
        c.enableAIRelight = true
        c.lightPositionX = 0.78
        c.lightPositionY = 0.25
        c.lightElevationZ = 0.55
        c.lightIntensity = 1.80
        c.lightTemperatureK = 8800
        c.specularStrength = 1.15
        c.surfaceRoughness = 0.16
        c.enableSSR = true
        c.ssrIntensity = 0.62
        c.depthFogStrength = 0.24
        c.enableVolumetricRays = true
        c.volumetricRayIntensity = 0.55
        c.enableHDRBloom = true
        c.bloomThreshold = 0.80
        c.bloomIntensity = 0.55
        c.rifeMode = .x2
        c.fsrScale = .quality1_5x
        c.hdrTransferMode = .pq
        c.hdrPeakNits = 1200
        c.contrast = 1.12
        c.saturation = 1.16
        return c
    }()

    static let dlssLikeEsports120Preset: ProcessingConfig = {
        var c = ProcessingConfig()
        c.enableAIRelight = false
        c.enableSSR = false
        c.enableVolumetricRays = false
        c.enableHDRBloom = true
        c.bloomThreshold = 1.15
        c.bloomIntensity = 0.20
        c.rifeMode = .x4
        c.enableFSR = true
        c.fsrScale = .performance2x
        c.fsrRcasSharpnessStops = 0.20
        c.hdrTransferMode = .hlg
        c.hdrPeakNits = 1000
        return c
    }()
}
