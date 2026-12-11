import Foundation
import CoreML
import Metal
import CoreVideo

/// RIFE v4.25 (IFNet_HDv3) CoreML + Metal 10-bit HDR Frame Interpolator
/// Runs coarse-to-fine bidirectional optical flow on Neural Engine / GPU at 512x256,
/// then warps full-resolution (up to 4K) RGBA16Float linear HDR frames in Metal.
final class RIFEInterpolator {
    static let flowWidth = 512
    static let flowHeight = 256

    private let context: MetalContext
    private var mlModel: MLModel?

    // Reusable IOSurface-backed CVPixelBuffers for zero-copy GPU downsampling -> CoreML input
    private var inputPB0: CVPixelBuffer?
    private var inputPB1: CVPixelBuffer?

    // Reusable shared-memory Metal textures for flow_uv (RGBA16Float) and blend_mask (R16Float)
    private var flowTexture: MTLTexture?
    private var maskTexture: MTLTexture?

    var isNeuralModelLoaded: Bool {
        mlModel != nil
    }

    init(context: MetalContext) {
        self.context = context
        self.inputPB0 = Self.makeMetalCompatiblePixelBuffer(width: Self.flowWidth, height: Self.flowHeight)
        self.inputPB1 = Self.makeMetalCompatiblePixelBuffer(width: Self.flowWidth, height: Self.flowHeight)

        let flowDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: Self.flowWidth,
            height: Self.flowHeight,
            mipmapped: false
        )
        flowDesc.usage = [.shaderRead]
        flowDesc.storageMode = .shared
        self.flowTexture = context.device.makeTexture(descriptor: flowDesc)

        let maskDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float,
            width: Self.flowWidth,
            height: Self.flowHeight,
            mipmapped: false
        )
        maskDesc.usage = [.shaderRead]
        maskDesc.storageMode = .shared
        self.maskTexture = context.device.makeTexture(descriptor: maskDesc)

        loadModel()
    }

    private func loadModel() {
        let config = MLModelConfiguration()
        config.computeUnits = .all

        if let compiledURL = Bundle.main.url(forResource: "LuminaRIFE", withExtension: "mlmodelc"),
           let model = try? MLModel(contentsOf: compiledURL, configuration: config) {
            self.mlModel = model
            print("[RIFEInterpolator] Loaded LuminaRIFE.mlmodelc")
            return
        }

        if let pkgURL = Bundle.main.url(forResource: "LuminaRIFE", withExtension: "mlpackage"),
           let tempCompiled = try? MLModel.compileModel(at: pkgURL),
           let model = try? MLModel(contentsOf: tempCompiled, configuration: config) {
            self.mlModel = model
            print("[RIFEInterpolator] Runtime-compiled LuminaRIFE.mlpackage")
        }
    }

    /// Prepares a frame pair (downsamples HDR -> sRGB 512x256 on GPU) and checks for hard scene cuts.
    /// Returns `true` if a hard camera cut was detected (caller should skip interpolation across cuts).
    func prepareFramePair(
        frame0LinearHDR: MTLTexture,
        frame1LinearHDR: MTLTexture,
        sceneCutThreshold: Float
    ) -> Bool {
        guard let pb0 = inputPB0,
              let pb1 = inputPB1,
              let (tex0, tok0) = context.makeTexture(from: pb0, pixelFormat: .bgra8Unorm),
              let (tex1, tok1) = context.makeTexture(from: pb1, pixelFormat: .bgra8Unorm),
              let cmd = context.commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            return false
        }

        _ = (tok0, tok1) // retain CVMetalTexture tokens across encoding
        enc.setComputePipelineState(context.downsampleHDRForRIFEPipeline)
        enc.setTexture(frame0LinearHDR, index: 0)
        enc.setTexture(tex0, index: 1)
        context.dispatch2D(encoder: enc, pipeline: context.downsampleHDRForRIFEPipeline, width: Self.flowWidth, height: Self.flowHeight)

        enc.setTexture(frame1LinearHDR, index: 0)
        enc.setTexture(tex1, index: 1)
        context.dispatch2D(encoder: enc, pipeline: context.downsampleHDRForRIFEPipeline, width: Self.flowWidth, height: Self.flowHeight)

        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        return Self.detectSceneCut(pb0: pb0, pb1: pb1, threshold: sceneCutThreshold)
    }

    /// Generates an intermediate full-resolution linear HDR frame at `timestep` in `(0, 1)`.
    /// Requires `prepareFramePair` to have been called for `(frame0LinearHDR, frame1LinearHDR)`.
    func interpolatePreparedPair(
        frame0LinearHDR: MTLTexture,
        frame1LinearHDR: MTLTexture,
        timestep: Float,
        isSceneCut: Bool,
        outputTexture: MTLTexture
    ) -> Bool {
        if isSceneCut {
            // Duplicate nearest frame cleanly across hard camera cuts to prevent morphing/ghosting
            let chosen = (timestep < 0.5) ? frame0LinearHDR : frame1LinearHDR
            guard let cmd = context.commandQueue.makeCommandBuffer(),
                  let blit = cmd.makeBlitCommandEncoder() else {
                return false
            }
            let copyW = min(chosen.width, outputTexture.width)
            let copyH = min(chosen.height, outputTexture.height)
            blit.copy(
                from: chosen,
                sourceSlice: 0,
                sourceLevel: 0,
                sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                sourceSize: MTLSize(width: copyW, height: copyH, depth: 1),
                to: outputTexture,
                destinationSlice: 0,
                destinationLevel: 0,
                destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
            )
            blit.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            return true
        }

        var usedNeuralFlow = false
        if let model = mlModel,
           let pb0 = inputPB0,
           let pb1 = inputPB1,
           let flowTex = flowTexture,
           let maskTex = maskTexture {
            do {
                let tArray = try MLMultiArray(shape: [1, 1, 1, 1], dataType: .float32)
                tArray[0] = NSNumber(value: timestep)

                let provider = try MLDictionaryFeatureProvider(dictionary: [
                    "img0": MLFeatureValue(pixelBuffer: pb0),
                    "img1": MLFeatureValue(pixelBuffer: pb1),
                    "timestep": MLFeatureValue(multiArray: tArray)
                ])
                let prediction = try model.prediction(from: provider)
                if let flowArr = prediction.featureValue(for: "flow_uv")?.multiArrayValue,
                   let maskArr = prediction.featureValue(for: "blend_mask")?.multiArrayValue {
                    Self.uploadFlowArray(flowArr, to: flowTex)
                    Self.uploadMaskArray(maskArr, to: maskTex)
                    usedNeuralFlow = true
                }
            } catch {
                print("[RIFEInterpolator] Neural prediction fallback: \(error.localizedDescription)")
            }
        }

        guard let flowTex = flowTexture,
              let maskTex = maskTexture,
              let cmd = context.commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            return false
        }

        struct RIFEWarpUniformsSwift {
            var flowSize: SIMD2<Float>
            var timestep: Float
            var useNeuralFlow: UInt32
        }

        var uniforms = RIFEWarpUniformsSwift(
            flowSize: SIMD2<Float>(Float(Self.flowWidth), Float(Self.flowHeight)),
            timestep: timestep,
            useNeuralFlow: usedNeuralFlow ? 1 : 0
        )

        enc.setComputePipelineState(context.rifeHDRWarpBlendPipeline)
        enc.setTexture(frame0LinearHDR, index: 0)
        enc.setTexture(frame1LinearHDR, index: 1)
        enc.setTexture(flowTex, index: 2)
        enc.setTexture(maskTex, index: 3)
        enc.setTexture(outputTexture, index: 4)
        enc.setBytes(&uniforms, length: MemoryLayout<RIFEWarpUniformsSwift>.stride, index: 0)
        context.dispatch2D(
            encoder: enc,
            pipeline: context.rifeHDRWarpBlendPipeline,
            width: outputTexture.width,
            height: outputTexture.height
        )
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return true
    }

    // MARK: - Zero-Loop MLMultiArray -> MTLTexture Uploaders

    private static func uploadFlowArray(_ array: MLMultiArray, to texture: MTLTexture) {
        // Expected shape: [1, 256, 512, 4] FLOAT16
        let h = flowHeight
        let w = flowWidth
        if array.dataType == .float16 && array.strides.count >= 4 {
            let rowStrideBytes = array.strides[1].intValue * MemoryLayout<UInt16>.stride
            array.withUnsafeBytes { rawBuf in
                guard let base = rawBuf.baseAddress else { return }
                texture.replace(
                    region: MTLRegionMake2D(0, 0, w, h),
                    mipmapLevel: 0,
                    withBytes: base,
                    bytesPerRow: rowStrideBytes
                )
            }
        }
    }

    private static func uploadMaskArray(_ array: MLMultiArray, to texture: MTLTexture) {
        // Expected shape: [1, 1, 256, 512] FLOAT16
        let h = flowHeight
        let w = flowWidth
        if array.dataType == .float16 && array.strides.count >= 4 {
            let rowStrideBytes = array.strides[2].intValue * MemoryLayout<UInt16>.stride
            array.withUnsafeBytes { rawBuf in
                guard let base = rawBuf.baseAddress else { return }
                texture.replace(
                    region: MTLRegionMake2D(0, 0, w, h),
                    mipmapLevel: 0,
                    withBytes: base,
                    bytesPerRow: rowStrideBytes
                )
            }
        }
    }

    // MARK: - Fast Strided L1 Luminance Scene-Cut Detector

    private static func detectSceneCut(pb0: CVPixelBuffer, pb1: CVPixelBuffer, threshold: Float) -> Bool {
        CVPixelBufferLockBaseAddress(pb0, .readOnly)
        CVPixelBufferLockBaseAddress(pb1, .readOnly)
        defer {
            CVPixelBufferUnlockBaseAddress(pb1, .readOnly)
            CVPixelBufferUnlockBaseAddress(pb0, .readOnly)
        }

        guard let base0 = CVPixelBufferGetBaseAddress(pb0),
              let base1 = CVPixelBufferGetBaseAddress(pb1) else {
            return false
        }

        let w = min(CVPixelBufferGetWidth(pb0), CVPixelBufferGetWidth(pb1))
        let h = min(CVPixelBufferGetHeight(pb0), CVPixelBufferGetHeight(pb1))
        let bpr0 = CVPixelBufferGetBytesPerRow(pb0)
        let bpr1 = CVPixelBufferGetBytesPerRow(pb1)

        var totalDiff: Float = 0.0
        var count: Int = 0
        for y in stride(from: 8, to: h - 8, by: 8) {
            let row0 = base0.advanced(by: y * bpr0).assumingMemoryBound(to: UInt8.self)
            let row1 = base1.advanced(by: y * bpr1).assumingMemoryBound(to: UInt8.self)
            for x in stride(from: 8, to: w - 8, by: 8) {
                let idx = x * 4
                let l0 = 0.114 * Float(row0[idx]) + 0.587 * Float(row0[idx + 1]) + 0.299 * Float(row0[idx + 2])
                let l1 = 0.114 * Float(row1[idx]) + 0.587 * Float(row1[idx + 1]) + 0.299 * Float(row1[idx + 2])
                totalDiff += abs(l0 - l1) / 255.0
                count += 1
            }
        }
        guard count > 0 else { return false }
        let meanDiff = totalDiff / Float(count)
        return meanDiff > threshold
    }

    private static func makeMetalCompatiblePixelBuffer(width: Int, height: Int) -> CVPixelBuffer? {
        let attrs: [CFString: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
            kCVPixelBufferMetalCompatibilityKey: true,
            kCVPixelBufferCGImageCompatibilityKey: true
        ]
        var pb: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &pb
        )
        return (status == kCVReturnSuccess) ? pb : nil
    }
}
