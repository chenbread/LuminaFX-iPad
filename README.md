# LuminaFX Studio (iPadOS)

**LuminaFX** 是一款專為 Apple Silicon (M1 / M2 / M4) iPad 打造的**純本機運算 AI 光影重塑、RIFE 補幀、AMD FSR 超解析度與 10-bit 真 HDR 影片後製工作站**。所有 AI 推論與像素渲染 100% 於 iPad 本機 Apple Neural Engine 與 Metal GPU 完成，無須連網或雲端算力。

---

## 核心技術架構

1. **AI 立體光影重塑與 SSR 擬真反射**
   - **單目深度推論**：內建 `Apple CoreML Depth Anything V2 Small (FP16)`，透過 Apple Neural Engine 即時推算場景深度，並結合雙邊時間軸平滑（Bilateral Temporal EMA）消除幀間閃爍。
   - **3D 表面法線與虛擬光源重打光（Relight）**：以 3×3 Scharr 梯度重建 3D 法線圖，支援互動拖曳虛擬光源位置、Z 軸高度、色溫（2500K–9500K）、Cook-Torrance GGX 微表面鏡面高光與螢幕空間接觸陰影。
   - **螢幕空間反射（SSR）與體積光（丁達爾效應）**：於深度緩衝區執行階層式光線步進（Ray Marching），模擬濕潤地面／金屬表面反射與遮擋式丁達爾體積光束，並搭配半解析度可分離高斯 FP16 線性 HDR Bloom。

2. **防閃退零拷貝串流架構（突破 iPadOS 記憶體限制）**
   - 全程透過 `CVMetalTextureCache` 與 `IOSurface` 進行零拷貝硬體緩衝區橋接，並以有界限紋理池（Bounded `MTLTexture` Pool）逐幀回收 VRAM，即使渲染 4K 120fps 長片亦能維持低記憶體占用並即時監控 iPad 溫控狀態（Thermal Throttling Guard）。

3. **Practical-RIFE v4.25 AI 補幀引擎**
   - 將 `Practical-RIFE v4.25 (IFNet_HDv3)` 轉換為 CoreML `MLProgram (FP16)`，推算雙向光流與遮擋融合遮罩，並在 Metal 中直接對全解析度 `RGBA16Float` 線性 HDR 影格進行扭曲合成（保留 >1000 nits 高光不裁切），支援 **2x / 4x 補幀**與 **Scene-Cut 鏡頭切換偵測**。

4. **AMD FidelityFX Super Resolution 1.0 (FSR 1.0)**
   - 原生 Metal Compute Shader 完整實作：
     - **Pass 1 — EASU (Edge-Adaptive Spatial Upsampling)**：12-tap 方向性各向異性 Lanczos2 核＋四鄰域防振鈴邊界夾制。
     - **Pass 2 — RCAS (Robust Contrast-Adaptive Sharpening)**：針對 HDR 線性空間調校的局部對比自適應無裁切銳化與高頻噪點抑制。

5. **10-bit 真 HDR 色彩管線**
   - 內部全程採用 `MTLPixelFormat.rgba16Float` Rec.2020 線性色域。
   - 支援原生 HLG / PQ HDR10 影片解碼，以及 **SDR 轉 HDR 逆色調映射（Inverse Tone Mapping, 400–1600 nits）**。
   - 預覽畫面啟用 `CAMetalLayer` **EDR (Extended Dynamic Range)** 即時顯示高光；匯出透過 `VideoToolbox` 硬體編碼 **10-bit `HEVC Main10` (`ITU-R BT.2100 HLG` / `SMPTE ST.2084 PQ`)** 並無損保留原音軌。

---

## 自動編譯 `.ipa` 與安裝方式

1. 本專案內建 GitHub Actions 自動化雲端編譯流程（[`.github/workflows/build-ipa.yml`](.github/workflows/build-ipa.yml)）：推送至 GitHub 後，會自動於 `macos-15` (Xcode 16) 下載並編譯 CoreML 模型、編譯 Metal Shader 與 SwiftUI 專案，並產出已附帶 Ad-hoc 簽章的 **`LuminaFX.ipa`** 發佈至 **GitHub Releases** 與 **Actions Artifacts**。
2. 在 iPad 上安裝 `LuminaFX.ipa`：
   - **SideStore / AltStore / Sideloadly / Feather**：直接匯入 `LuminaFX.ipa` 以個人 Apple ID 或開發者憑證簽名安裝。
   - **TrollStore**（支援之 iPadOS 版本）：可直接開啟 `LuminaFX.ipa` 安裝。
