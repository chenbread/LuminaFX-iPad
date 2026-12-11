import Foundation
import Metal
import MetalKit
import CoreVideo
import UIKit
import Darwin

/// Central Metal GPU Context & Zero-Copy Texture Pool
/// Designed to prevent iPadOS Jetsam memory termination during 4K 10-bit HDR video rendering.
final class MetalContext {
    static let shared: MetalContext? = MetalContext()

    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let library: MTLLibrary
    let textureCache: CVMetalTextureCache

    // Compute Pipelines
    let colorToLinearHDRPipeline: MTLComputePipelineState
    let depthTemporalAndNormalsPipeline: MTLComputePipelineState
    let deferredRelightAndSSRPipeline: MTLComputePipelineState
    let volumetricLightRaysPipeline: MTLComputePipelineState
    let hdrBloomExtractPipeline: MTLComputePipelineState
    let hdrBloomBlurAndCompositePipeline: MTLComputePipelineState
    let downsampleHDRForRIFEPipeline: MTLComputePipelineState
    let rifeHDRWarpBlendPipeline: MTLComputePipelineState
    let fsrEasuHDRPipeline: MTLComputePipelineState
    let fsrRcasHDRPipeline: MTLComputePipelineState
    let linearHDRToOutputPipeline: MTLComputePipelineState

    // Reusable Texture Pool
    private struct TextureKey: Hashable {
        let width: Int
        let height: Int
        let format: UInt
    }

    private let poolLock = NSLock()
    private var freeTextures: [TextureKey: [MTLTexture]] = [:]

    private init?() {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue(),
              let lib = dev.makeDefaultLibrary() else {
            return nil
        }

        var cache: CVMetalTextureCache?
        guard CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, dev, nil, &cache) == kCVReturnSuccess,
              let unwrappedCache = cache else {
            return nil
        }

        func buildPipeline(_ name: String) -> MTLComputePipelineState? {
            guard let fn = lib.makeFunction(name: name) else {
                print("[MetalContext] Missing shader function: \(name)")
                return nil
            }
            return try? dev.makeComputePipelineState(function: fn)
        }

        guard let p1 = buildPipeline("colorToLinearHDR"),
              let p2 = buildPipeline("depthTemporalAndNormals"),
              let p3 = buildPipeline("deferredRelightAndSSR"),
              let p4 = buildPipeline("volumetricLightRays"),
              let p5 = buildPipeline("hdrBloomExtract"),
              let p6 = buildPipeline("hdrBloomBlurAndComposite"),
              let p6b = buildPipeline("downsampleHDRForRIFE"),
              let p7 = buildPipeline("rifeHDRWarpBlend"),
              let p8 = buildPipeline("fsrEasuHDR"),
              let p9 = buildPipeline("fsrRcasHDR"),
              let p10 = buildPipeline("linearHDRToOutput") else {
            return nil
        }

        self.device = dev
        self.commandQueue = queue
        self.library = lib
        self.textureCache = unwrappedCache

        self.colorToLinearHDRPipeline = p1
        self.depthTemporalAndNormalsPipeline = p2
        self.deferredRelightAndSSRPipeline = p3
        self.volumetricLightRaysPipeline = p4
        self.hdrBloomExtractPipeline = p5
        self.hdrBloomBlurAndCompositePipeline = p6
        self.downsampleHDRForRIFEPipeline = p6b
        self.rifeHDRWarpBlendPipeline = p7
        self.fsrEasuHDRPipeline = p8
        self.fsrRcasHDRPipeline = p9
        self.linearHDRToOutputPipeline = p10

        NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.purgePool()
        }
    }

    // MARK: - Pooled Texture Allocation (FP16 HDR / R16Float)

    func checkoutTexture(width: Int, height: Int, pixelFormat: MTLPixelFormat = .rgba16Float) -> MTLTexture? {
        let safeW = max(width, 1)
        let safeH = max(height, 1)
        let key = TextureKey(width: safeW, height: safeH, format: pixelFormat.rawValue)

        poolLock.lock()
        if var bucket = freeTextures[key], !bucket.isEmpty {
            let tex = bucket.removeLast()
            freeTextures[key] = bucket
            poolLock.unlock()
            return tex
        }
        poolLock.unlock()

        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: safeW,
            height: safeH,
            mipmapped: false
        )
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .private
        return device.makeTexture(descriptor: desc)
    }

    func recycleTexture(_ texture: MTLTexture?) {
        guard let tex = texture else { return }
        let key = TextureKey(width: tex.width, height: tex.height, format: tex.pixelFormat.rawValue)
        poolLock.lock()
        var bucket = freeTextures[key, default: []]
        if bucket.count < 8 {
            bucket.append(tex)
            freeTextures[key] = bucket
        }
        poolLock.unlock()
    }

    func purgePool() {
        poolLock.lock()
        freeTextures.removeAll()
        poolLock.unlock()
        CVMetalTextureCacheFlush(textureCache, 0)
    }

    // MARK: - Zero-Copy CVPixelBuffer -> MTLTexture Bridge

    func makeTexture(from pixelBuffer: CVPixelBuffer, pixelFormat: MTLPixelFormat = .rgba16Float, planeIndex: Int = 0) -> (MTLTexture, CVMetalTexture)? {
        let width = CVPixelBufferGetWidthOfPlane(pixelBuffer, planeIndex) > 0
            ? CVPixelBufferGetWidthOfPlane(pixelBuffer, planeIndex)
            : CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeightOfPlane(pixelBuffer, planeIndex) > 0
            ? CVPixelBufferGetHeightOfPlane(pixelBuffer, planeIndex)
            : CVPixelBufferGetHeight(pixelBuffer)

        var cvMetalTex: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            textureCache,
            pixelBuffer,
            nil,
            pixelFormat,
            width,
            height,
            planeIndex,
            &cvMetalTex
        )
        guard status == kCVReturnSuccess,
              let unwrappedCVTex = cvMetalTex,
              let mtlTex = CVMetalTextureGetTexture(unwrappedCVTex) else {
            return nil
        }
        return (mtlTex, unwrappedCVTex)
    }

    // MARK: - Compute Dispatch Helper

    func dispatch2D(encoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, width: Int, height: Int) {
        encoder.setComputePipelineState(pipeline)
        let w = min(16, pipeline.threadExecutionWidth)
        let h = max(1, min(16, pipeline.maxTotalThreadsPerThreadgroup / max(w, 1)))
        let threadsPerGroup = MTLSize(width: w, height: h, depth: 1)
        let threadsPerGrid = MTLSize(width: width, height: height, depth: 1)
        encoder.dispatchThreads(threadsPerGrid, threadsPerThreadgroup: threadsPerGroup)
    }

    // MARK: - Live iPadOS Physical Memory Footprint Telemetry (MB)

    static func currentMemoryFootprintMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size) / 4
        let kerr: kern_return_t = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kerr == KERN_SUCCESS else { return 0.0 }
        return Double(info.phys_footprint) / (1024.0 * 1024.0)
    }
}
