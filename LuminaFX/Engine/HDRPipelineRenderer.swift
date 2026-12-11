import Foundation
import Metal
import CoreVideo
import simd

/// Detected color space metadata of an input CVPixelBuffer
struct InputColorMetadata {
    let transferCode: UInt32   // 0 = SDR Rec.709/sRGB, 1 = HLG, 2 = PQ
    let isRec2020: UInt32      // 1 = Rec.2020 primaries, 0 = Rec.709

    static func detect(from pixelBuffer: CVPixelBuffer) -> InputColorMetadata {
        var transferCode: UInt32 = 0
        var is2020: UInt32 = 0

        if let tfCF = CVBufferCopyAttachment(pixelBuffer, kCVImageBufferTransferFunctionKey, nil),
           let tf = tfCF as? String {
            if tf == (kCVImageBufferTransferFunction_ITU_R_2100_HLG as String) {
                transferCode = 1
            } else if tf == (kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ as String) {
                transferCode = 2
            }
        }

        if let primCF = CVBufferCopyAttachment(pixelBuffer, kCVImageBufferColorPrimariesKey, nil),
           let prim = primCF as? String {
            if prim == (kCVImageBufferColorPrimaries_ITU_R_2020 as String) {
                is2020 = 1
            }
        }

        return InputColorMetadata(transferCode: transferCode, isRec2020: is2020)
    }
}

/// Orchestrates the 10-bit Linear FP16 HDR GPU Compute Pipeline:
/// Stage A: Input Decode / ITM -> CoreML Depth -> Temporal Bilateral Normal Map -> 3D Relight + SSR -> Volumetric God Rays -> HDR Bloom
/// Stage C: AMD FSR 1.0 (EASU + RCAS) -> Output Transfer (Linear EDR / 10-bit HLG / 10-bit PQ / SDR ACES)
final class HDRPipelineRenderer {
    let context: MetalContext
    let depthEstimator: DepthEstimator

    // Persistent previous-frame smoothed depth texture for temporal anti-flicker EMA
    private var prevSmoothedDepthTexture: MTLTexture?

    init(context: MetalContext) {
        self.context = context
        self.depthEstimator = DepthEstimator(context: context)
    }

    func resetTemporalState() {
        context.recycleTexture(prevSmoothedDepthTexture)
        prevSmoothedDepthTexture = nil
        depthEstimator.resetTemporalState()
    }

    // MARK: - Swift ABI-Matched Shader Uniforms

    private struct ColorDecodeUniformsSwift {
        var inputTransfer: UInt32
        var inputIsRec2020: UInt32
        var enableITM: UInt32
        var peakHeadroom: Float
        var exposureGain: Float
        var contrast: Float
        var saturation: Float
        var pad0: Float = 0
    }

    private struct DepthProcessUniformsSwift {
        var temporalWeight: Float
        var normalStrength: Float
        var hasPreviousDepth: Float
        var depthMin: Float
        var depthInvRange: Float
        var pad0: Float = 0
        var pad1: SIMD2<Float> = .zero
    }

    private struct RelightSSRUniformsSwift {
        var lightPosAndIntensity: SIMD4<Float>
        var lightColorAndAmbient: SIMD4<Float>
        var materialParams: SIMD4<Float>
        var ssrAndDebugParams: SIMD4<Float>
    }

    private struct VolumetricUniformsSwift {
        var lightScreenPos: SIMD2<Float>
        var intensity: Float
        var decay: Float
    }

    private struct BloomUniformsSwift {
        var threshold: Float
        var intensity: Float
        var texelStep: SIMD2<Float>
    }

    private struct FSREasuUniformsSwift {
        var srcSize: SIMD2<Float>
        var dstSize: SIMD2<Float>
        var invSrcSize: SIMD2<Float>
        var invDstSize: SIMD2<Float>
    }

    private struct FSRRcasUniformsSwift {
        var sharpnessLobeScale: Float
        var enableDenoise: UInt32
        var pad: SIMD2<UInt32> = .zero
    }

    private struct OutputEncodeUniformsSwift {
        var outputTransfer: UInt32
        var splitWipeX: Float
        var enableSplitCompare: UInt32
        var peakHeadroom: Float
    }

    // MARK: - Stage A: Base-Resolution HDR Decode + AI Lighting + SSR + Volumetric + Bloom

    /// Processes a raw video `CVPixelBuffer` into a caller-owned pooled `RGBA16Float` Linear Rec.2020 HDR texture
    /// (and optionally returns the decoded original linear texture for split-screen Before/After preview).
    /// Caller MUST recycle returned textures via `context.recycleTexture(...)`.
    func processBaseHDRFrame(
        pixelBuffer: CVPixelBuffer,
        config: ProcessingConfig,
        retainOriginalLinear: Bool = false
    ) -> (processedLinear: MTLTexture, originalLinear: MTLTexture?)? {
        let srcW = CVPixelBufferGetWidth(pixelBuffer)
        let srcH = CVPixelBufferGetHeight(pixelBuffer)
        let ostype = CVPixelBufferGetPixelFormatType(pixelBuffer)
        let inputMTLFormat: MTLPixelFormat = (ostype == kCVPixelFormatType_64RGBAHalf) ? .rgba16Float : .bgra8Unorm

        guard let (inTex, inToken) = context.makeTexture(from: pixelBuffer, pixelFormat: inputMTLFormat),
              let baseLinearTex = context.checkoutTexture(width: srcW, height: srcH, pixelFormat: .rgba16Float) else {
            return nil
        }

        let colorMeta = InputColorMetadata.detect(from: pixelBuffer)
        let peakHeadroom = max(config.hdrPeakNits / 203.0, 1.0)

        let needsDepthPass = config.enableAIRelight || config.enableSSR || config.enableVolumetricRays || (config.debugViewMode != 0) || (config.depthFogStrength > 0.005)
        let depthResult: DepthFrameResult? = needsDepthPass
            ? depthEstimator.estimateDepth(for: pixelBuffer)
            : nil

        guard let cmd = context.commandQueue.makeCommandBuffer() else {
            context.recycleTexture(baseLinearTex)
            return nil
        }

        // Keep CVMetalTexture tokens alive until GPU command buffer completes
        let depthToken = depthResult?.backingToken
        cmd.addCompletedHandler { _ in
            _ = (inToken, depthToken)
        }

        // 1. Decode to Linear Rec.2020 FP16 + SDR-to-HDR Inverse Tone Mapping
        if let enc = cmd.makeComputeCommandEncoder() {
            var decodeU = ColorDecodeUniformsSwift(
                inputTransfer: colorMeta.transferCode,
                inputIsRec2020: colorMeta.isRec2020,
                enableITM: (config.enableSDRToHDRITM && config.hdrTransferMode.isHDR) ? 1 : 0,
                peakHeadroom: peakHeadroom,
                exposureGain: exp2(config.exposureEV),
                contrast: config.contrast,
                saturation: config.saturation
            )
            enc.setTexture(inTex, index: 0)
            enc.setTexture(baseLinearTex, index: 1)
            enc.setBytes(&decodeU, length: MemoryLayout<ColorDecodeUniformsSwift>.stride, index: 0)
            context.dispatch2D(encoder: enc, pipeline: context.colorToLinearHDRPipeline, width: srcW, height: srcH)
            enc.endEncoding()
        }

        var currentTex = baseLinearTex
        var originalCopy: MTLTexture? = nil
        if retainOriginalLinear {
            if let copyTex = context.checkoutTexture(width: srcW, height: srcH, pixelFormat: .rgba16Float),
               let blit = cmd.makeBlitCommandEncoder() {
                blit.copy(
                    from: baseLinearTex,
                    sourceSlice: 0,
                    sourceLevel: 0,
                    sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                    sourceSize: MTLSize(width: srcW, height: srcH, depth: 1),
                    to: copyTex,
                    destinationSlice: 0,
                    destinationLevel: 0,
                    destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
                )
                blit.endEncoding()
                originalCopy = copyTex
            }
        }

        // 2. AI Depth Temporal Filtering + 3D Normal Map + Deferred Relight + SSR
        var activeDepthTex: MTLTexture? = nil
        if needsDepthPass,
           let dRes = depthResult,
           let smoothedDepthTex = context.checkoutTexture(width: srcW, height: srcH, pixelFormat: .r16Float),
           let normalTex = context.checkoutTexture(width: srcW, height: srcH, pixelFormat: .rgba16Float),
           let litTex = context.checkoutTexture(width: srcW, height: srcH, pixelFormat: .rgba16Float) {

            let hasPrev = (prevSmoothedDepthTexture != nil && prevSmoothedDepthTexture?.width == srcW && prevSmoothedDepthTexture?.height == srcH)
            let prevTex = hasPrev ? prevSmoothedDepthTexture! : dRes.rawDepthTexture

            if let enc = cmd.makeComputeCommandEncoder() {
                var depthU = DepthProcessUniformsSwift(
                    temporalWeight: config.temporalDepthSmoothing,
                    normalStrength: config.normalStrength,
                    hasPreviousDepth: hasPrev ? 1.0 : 0.0,
                    depthMin: dRes.depthMin,
                    depthInvRange: dRes.depthInvRange
                )
                enc.setTexture(dRes.rawDepthTexture, index: 0)
                enc.setTexture(prevTex, index: 1)
                enc.setTexture(currentTex, index: 2)
                enc.setTexture(smoothedDepthTex, index: 3)
                enc.setTexture(normalTex, index: 4)
                enc.setBytes(&depthU, length: MemoryLayout<DepthProcessUniformsSwift>.stride, index: 0)
                context.dispatch2D(encoder: enc, pipeline: context.depthTemporalAndNormalsPipeline, width: srcW, height: srcH)

                let lCol = config.lightColorLinearRGB
                var relightU = RelightSSRUniformsSwift(
                    lightPosAndIntensity: SIMD4<Float>(config.lightPositionX, config.lightPositionY, config.lightElevationZ, config.lightIntensity),
                    lightColorAndAmbient: SIMD4<Float>(lCol.x, lCol.y, lCol.z, config.ambientFill),
                    materialParams: SIMD4<Float>(config.specularStrength, config.surfaceRoughness, config.shadowStrength, config.depthFogStrength),
                    ssrAndDebugParams: SIMD4<Float>(
                        config.enableAIRelight ? 1.0 : 0.0,
                        config.enableSSR ? 1.0 : 0.0,
                        config.ssrIntensity,
                        Float(config.debugViewMode)
                    )
                )
                enc.setTexture(currentTex, index: 0)
                enc.setTexture(smoothedDepthTex, index: 1)
                enc.setTexture(normalTex, index: 2)
                enc.setTexture(litTex, index: 3)
                enc.setBytes(&relightU, length: MemoryLayout<RelightSSRUniformsSwift>.stride, index: 0)
                context.dispatch2D(encoder: enc, pipeline: context.deferredRelightAndSSRPipeline, width: srcW, height: srcH)
                enc.endEncoding()
            }

            context.recycleTexture(normalTex)
            context.recycleTexture(currentTex)
            currentTex = litTex

            // Swap temporal depth history buffer
            context.recycleTexture(prevSmoothedDepthTexture)
            prevSmoothedDepthTexture = smoothedDepthTex
            activeDepthTex = smoothedDepthTex
        }

        // 3. Volumetric God Rays (Tyndall Effect)
        if config.enableVolumetricRays && config.debugViewMode == 0,
           let depthTex = activeDepthTex,
           let rayOutTex = context.checkoutTexture(width: srcW, height: srcH, pixelFormat: .rgba16Float) {
            if let enc = cmd.makeComputeCommandEncoder() {
                var volU = VolumetricUniformsSwift(
                    lightScreenPos: SIMD2<Float>(config.lightPositionX, config.lightPositionY),
                    intensity: config.volumetricRayIntensity,
                    decay: config.volumetricRayDecay
                )
                enc.setTexture(currentTex, index: 0)
                enc.setTexture(depthTex, index: 1)
                enc.setTexture(rayOutTex, index: 2)
                enc.setBytes(&volU, length: MemoryLayout<VolumetricUniformsSwift>.stride, index: 0)
                context.dispatch2D(encoder: enc, pipeline: context.volumetricLightRaysPipeline, width: srcW, height: srcH)
                enc.endEncoding()
            }
            context.recycleTexture(currentTex)
            currentTex = rayOutTex
        }

        // 4. Multi-Pass Linear FP16 HDR Bloom (Half-Res Separable Gaussian)
        if config.enableHDRBloom && config.debugViewMode == 0 && config.bloomIntensity > 0.005 {
            let bloomW = max(srcW / 2, 1)
            let bloomH = max(srcH / 2, 1)
            if let bloomExtractTex = context.checkoutTexture(width: bloomW, height: bloomH, pixelFormat: .rgba16Float),
               let bloomTempTex = context.checkoutTexture(width: bloomW, height: bloomH, pixelFormat: .rgba16Float),
               let bloomCompositeTex = context.checkoutTexture(width: srcW, height: srcH, pixelFormat: .rgba16Float) {
                if let enc = cmd.makeComputeCommandEncoder() {
                    var extractU = BloomUniformsSwift(
                        threshold: config.bloomThreshold,
                        intensity: config.bloomIntensity,
                        texelStep: .zero
                    )
                    enc.setTexture(currentTex, index: 0)
                    enc.setTexture(bloomExtractTex, index: 1)
                    enc.setBytes(&extractU, length: MemoryLayout<BloomUniformsSwift>.stride, index: 0)
                    context.dispatch2D(encoder: enc, pipeline: context.hdrBloomExtractPipeline, width: bloomW, height: bloomH)

                    // Horizontal blur pass (intensity < 0 signals blur-only intermediate pass)
                    var blurHU = BloomUniformsSwift(
                        threshold: config.bloomThreshold,
                        intensity: -1.0,
                        texelStep: SIMD2<Float>(1.0 / Float(bloomW), 0.0)
                    )
                    enc.setTexture(bloomExtractTex, index: 0)
                    enc.setTexture(currentTex, index: 1)
                    enc.setTexture(bloomTempTex, index: 2)
                    enc.setBytes(&blurHU, length: MemoryLayout<BloomUniformsSwift>.stride, index: 0)
                    context.dispatch2D(encoder: enc, pipeline: context.hdrBloomBlurAndCompositePipeline, width: bloomW, height: bloomH)

                    // Vertical blur + full-res HDR additive composite
                    var blurVU = BloomUniformsSwift(
                        threshold: config.bloomThreshold,
                        intensity: config.bloomIntensity,
                        texelStep: SIMD2<Float>(0.0, 1.0 / Float(bloomH))
                    )
                    enc.setTexture(bloomTempTex, index: 0)
                    enc.setTexture(currentTex, index: 1)
                    enc.setTexture(bloomCompositeTex, index: 2)
                    enc.setBytes(&blurVU, length: MemoryLayout<BloomUniformsSwift>.stride, index: 0)
                    context.dispatch2D(encoder: enc, pipeline: context.hdrBloomBlurAndCompositePipeline, width: srcW, height: srcH)
                    enc.endEncoding()
                }
                context.recycleTexture(bloomExtractTex)
                context.recycleTexture(bloomTempTex)
                context.recycleTexture(currentTex)
                currentTex = bloomCompositeTex
            }
        }

        cmd.commit()
        cmd.waitUntilCompleted()
        return (currentTex, originalCopy)
    }

    // MARK: - Stage C: AMD FSR 1.0 (EASU + RCAS) & Final HDR / EDR Output Encoding

    /// Upscales `linearHDRTexture` with AMD FSR 1.0 (EASU + RCAS) to `destinationTexture`'s dimensions
    /// and applies the target transfer function (`isLiveEDRPreview = true` outputs Linear Rec.2020 EDR).
    func upscaleAndEncode(
        linearHDRTexture: MTLTexture,
        originalLinearTexture: MTLTexture?,
        to destinationTexture: MTLTexture,
        config: ProcessingConfig,
        isLiveEDRPreview: Bool,
        splitWipeX: Float = 0.0,
        enableSplitCompare: Bool = false
    ) {
        let dstW = destinationTexture.width
        let dstH = destinationTexture.height
        let srcW = linearHDRTexture.width
        let srcH = linearHDRTexture.height

        guard let cmd = context.commandQueue.makeCommandBuffer() else { return }

        var workingTex = linearHDRTexture
        var ownedWorkingTex: MTLTexture? = nil

        // 1. AMD FSR 1.0 Pass 1: EASU (Edge-Adaptive Spatial Upsampling)
        let shouldRunEASU = config.enableFSR && (dstW != srcW || dstH != srcH)
        if shouldRunEASU,
           let easuTex = context.checkoutTexture(width: dstW, height: dstH, pixelFormat: .rgba16Float),
           let enc = cmd.makeComputeCommandEncoder() {
            var easuU = FSREasuUniformsSwift(
                srcSize: SIMD2<Float>(Float(srcW), Float(srcH)),
                dstSize: SIMD2<Float>(Float(dstW), Float(dstH)),
                invSrcSize: SIMD2<Float>(1.0 / Float(srcW), 1.0 / Float(srcH)),
                invDstSize: SIMD2<Float>(1.0 / Float(dstW), 1.0 / Float(dstH))
            )
            enc.setTexture(workingTex, index: 0)
            enc.setTexture(easuTex, index: 1)
            enc.setBytes(&easuU, length: MemoryLayout<FSREasuUniformsSwift>.stride, index: 0)
            context.dispatch2D(encoder: enc, pipeline: context.fsrEasuHDRPipeline, width: dstW, height: dstH)
            enc.endEncoding()
            workingTex = easuTex
            ownedWorkingTex = easuTex
        }

        // 2. AMD FSR 1.0 Pass 2: RCAS (Robust Contrast-Adaptive Sharpening)
        if config.enableFSR,
           let rcasTex = context.checkoutTexture(width: workingTex.width, height: workingTex.height, pixelFormat: .rgba16Float),
           let enc = cmd.makeComputeCommandEncoder() {
            var rcasU = FSRRcasUniformsSwift(
                sharpnessLobeScale: exp2(-config.fsrRcasSharpnessStops),
                enableDenoise: config.fsrDenoise ? 1 : 0
            )
            enc.setTexture(workingTex, index: 0)
            enc.setTexture(rcasTex, index: 1)
            enc.setBytes(&rcasU, length: MemoryLayout<FSRRcasUniformsSwift>.stride, index: 0)
            context.dispatch2D(encoder: enc, pipeline: context.fsrRcasHDRPipeline, width: rcasTex.width, height: rcasTex.height)
            enc.endEncoding()

            context.recycleTexture(ownedWorkingTex)
            workingTex = rcasTex
            ownedWorkingTex = rcasTex
        }

        // 3. Final Output Encoding (0 = Linear EDR Rec.2020, 1 = HLG, 2 = PQ, 3 = SDR ACES)
        let outputTransferCode: UInt32
        if isLiveEDRPreview {
            outputTransferCode = config.hdrTransferMode.isHDR ? 0 : 3
        } else {
            switch config.hdrTransferMode {
            case .hlg: outputTransferCode = 1
            case .pq:  outputTransferCode = 2
            case .sdr: outputTransferCode = 3
            }
        }

        if let enc = cmd.makeComputeCommandEncoder() {
            let origTex = originalLinearTexture ?? workingTex
            var outU = OutputEncodeUniformsSwift(
                outputTransfer: outputTransferCode,
                splitWipeX: splitWipeX,
                enableSplitCompare: (enableSplitCompare && originalLinearTexture != nil) ? 1 : 0,
                peakHeadroom: max(config.hdrPeakNits / 203.0, 1.0)
            )
            enc.setTexture(workingTex, index: 0)
            enc.setTexture(origTex, index: 1)
            enc.setTexture(destinationTexture, index: 2)
            enc.setBytes(&outU, length: MemoryLayout<OutputEncodeUniformsSwift>.stride, index: 0)
            context.dispatch2D(encoder: enc, pipeline: context.linearHDRToOutputPipeline, width: dstW, height: dstH)
            enc.endEncoding()
        }

        cmd.commit()
        cmd.waitUntilCompleted()
        context.recycleTexture(ownedWorkingTex)
    }
}
