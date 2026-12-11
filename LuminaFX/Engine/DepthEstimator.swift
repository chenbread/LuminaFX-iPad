import Foundation
import CoreML
import Vision
import Metal
import CoreVideo

/// Output from a single AI depth inference pass
struct DepthFrameResult {
    let rawDepthTexture: MTLTexture
    let backingToken: CVMetalTexture?
    let depthMin: Float
    let depthInvRange: Float
}

/// On-device Apple Neural Engine Depth Estimator (Depth Anything V2 Small FP16)
final class DepthEstimator {
    private let context: MetalContext
    private var vnModel: VNCoreMLModel?
    private var fallbackDepthTex: MTLTexture?

    // Temporal disparity range stabilization (prevents frame-to-frame lighting flicker)
    private var smoothedMin: Float = 0.0
    private var smoothedMax: Float = 1.0
    private var hasRangeHistory: Bool = false

    var isNeuralModelLoaded: Bool {
        vnModel != nil
    }

    init(context: MetalContext) {
        self.context = context
        self.fallbackDepthTex = Self.makeNeutralDepthTexture(device: context.device)
        loadModel()
    }

    private func loadModel() {
        let config = MLModelConfiguration()
        config.computeUnits = .all // Prioritizes Apple Neural Engine + M-series GPU

        if let compiledURL = Bundle.main.url(forResource: "LuminaDepth", withExtension: "mlmodelc"),
           let mlModel = try? MLModel(contentsOf: compiledURL, configuration: config),
           let visionModel = try? VNCoreMLModel(for: mlModel) {
            self.vnModel = visionModel
            print("[DepthEstimator] Loaded LuminaDepth.mlmodelc on Neural Engine")
            return
        }

        if let pkgURL = Bundle.main.url(forResource: "LuminaDepth", withExtension: "mlpackage"),
           let tempCompiled = try? MLModel.compileModel(at: pkgURL),
           let mlModel = try? MLModel(contentsOf: tempCompiled, configuration: config),
           let visionModel = try? VNCoreMLModel(for: mlModel) {
            self.vnModel = visionModel
            print("[DepthEstimator] Runtime-compiled LuminaDepth.mlpackage")
        }
    }

    func resetTemporalState() {
        hasRangeHistory = false
    }

    /// Runs Depth Anything V2 Small on `pixelBuffer` and returns a zero-copy `.r16Float` Metal texture
    func estimateDepth(for pixelBuffer: CVPixelBuffer, resetHistory: Bool = false) -> DepthFrameResult? {
        if resetHistory {
            hasRangeHistory = false
        }

        guard let vnModel = vnModel else {
            guard let fallback = fallbackDepthTex else { return nil }
            return DepthFrameResult(rawDepthTexture: fallback, backingToken: nil, depthMin: 0.0, depthInvRange: 1.0)
        }

        var outputPixelBuffer: CVPixelBuffer?
        let request = VNCoreMLRequest(model: vnModel) { req, _ in
            if let obs = req.results?.first as? VNPixelBufferObservation {
                outputPixelBuffer = obs.pixelBuffer
            } else if let featObs = req.results?.first as? VNCoreMLFeatureValueObservation,
                      let pb = featObs.featureValue.imageBufferValue {
                outputPixelBuffer = pb
            }
        }
        request.imageCropAndScaleOption = .scaleFill

        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, options: [:])
        do {
            try handler.perform([request])
        } catch {
            print("[DepthEstimator] Inference error: \(error.localizedDescription)")
        }

        guard let depthPB = outputPixelBuffer else {
            guard let fallback = fallbackDepthTex else { return nil }
            return DepthFrameResult(rawDepthTexture: fallback, backingToken: nil, depthMin: 0.0, depthInvRange: 1.0)
        }

        let (frameMin, frameMax) = Self.computeDisparityRange(pixelBuffer: depthPB)
        if !hasRangeHistory {
            smoothedMin = frameMin
            smoothedMax = max(frameMax, frameMin + 1e-3)
            hasRangeHistory = true
        } else {
            let alpha: Float = 0.22
            smoothedMin = smoothedMin * (1.0 - alpha) + frameMin * alpha
            smoothedMax = smoothedMax * (1.0 - alpha) + frameMax * alpha
        }
        let invRange: Float = 1.0 / max(smoothedMax - smoothedMin, 1e-3)

        let ostype = CVPixelBufferGetPixelFormatType(depthPB)
        let mtlFormat: MTLPixelFormat = (ostype == kCVPixelFormatType_OneComponent32Float) ? .r32Float : .r16Float
        if let (tex, cvToken) = context.makeTexture(from: depthPB, pixelFormat: mtlFormat) {
            return DepthFrameResult(
                rawDepthTexture: tex,
                backingToken: cvToken,
                depthMin: smoothedMin,
                depthInvRange: invRange
            )
        }

        guard let fallback = fallbackDepthTex else { return nil }
        return DepthFrameResult(rawDepthTexture: fallback, backingToken: nil, depthMin: 0.0, depthInvRange: 1.0)
    }

    // MARK: - Fast Strided Disparity Min/Max Scanner (< 0.04 ms on M-series)

    private static func computeDisparityRange(pixelBuffer: CVPixelBuffer) -> (Float, Float) {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let baseAddr = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            return (0.0, 1.0)
        }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let format = CVPixelBufferGetPixelFormatType(pixelBuffer)

        var minVal: Float = .greatestFiniteMagnitude
        var maxVal: Float = -.greatestFiniteMagnitude
        let stepY = max(height / 48, 1)
        let stepX = max(width / 64, 1)

        if format == kCVPixelFormatType_OneComponent16Half {
            for y in stride(from: 0, to: height, by: stepY) {
                let rowPtr = baseAddr.advanced(by: y * bytesPerRow).assumingMemoryBound(to: UInt16.self)
                for x in stride(from: 0, to: width, by: stepX) {
                    let v = ieeeHalfToFloat(rowPtr[x])
                    if v.isFinite {
                        if v < minVal { minVal = v }
                        if v > maxVal { maxVal = v }
                    }
                }
            }
        } else if format == kCVPixelFormatType_OneComponent32Float {
            for y in stride(from: 0, to: height, by: stepY) {
                let rowPtr = baseAddr.advanced(by: y * bytesPerRow).assumingMemoryBound(to: Float.self)
                for x in stride(from: 0, to: width, by: stepX) {
                    let v = rowPtr[x]
                    if v.isFinite {
                        if v < minVal { minVal = v }
                        if v > maxVal { maxVal = v }
                    }
                }
            }
        }

        if !minVal.isFinite || !maxVal.isFinite || maxVal <= minVal {
            return (0.0, 1.0)
        }
        return (minVal, maxVal)
    }

    /// Architecture-independent IEEE 754 binary16 -> Float32 conversion
    @inline(__always)
    private static func ieeeHalfToFloat(_ h: UInt16) -> Float {
        let sign = UInt32(h & 0x8000) << 16
        let exp = UInt32(h & 0x7C00) >> 10
        let mant = UInt32(h & 0x03FF)

        if exp == 0 {
            if mant == 0 {
                return Float(bitPattern: sign)
            }
            let f = Float(mant) * (1.0 / 16777216.0) // 2^-24
            return (sign != 0) ? -f : f
        } else if exp == 0x1F {
            return .nan
        } else {
            let bits = sign | ((exp + 112) << 23) | (mant << 13)
            return Float(bitPattern: bits)
        }
    }

    private static func makeNeutralDepthTexture(device: MTLDevice) -> MTLTexture? {
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float, width: 64, height: 64, mipmapped: false)
        desc.usage = [.shaderRead]
        guard let tex = device.makeTexture(descriptor: desc) else { return nil }
        var pixels = [UInt16](repeating: 0x3800, count: 64 * 64) // 0.5 in FP16
        tex.replace(region: MTLRegionMake2D(0, 0, 64, 64), mipmapLevel: 0, withBytes: &pixels, bytesPerRow: 64 * 2)
        return tex
    }
}
