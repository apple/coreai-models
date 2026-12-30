// swift-tools-version: 6.0

// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import PackageDescription

let package = Package(
    name: "coreai-models",
    platforms: [.macOS("27.0"), .iOS("27.0")],
    products: [
        .library(
            name: "CoreAILM",
            targets: [
                "CoreAILanguageModels"
            ]
        ),
        .library(
            name: "CoreAIDiffusion",
            targets: [
                "CoreAIDiffusionPipeline"
            ]
        ),
        .library(
            name: "CoreAIVideoDiffusion",
            targets: [
                "CoreAIVideoDiffusionPipeline"
            ]
        ),
        .library(
            name: "CoreAISegmentation",
            targets: [
                "CoreAIImageSegmenter"
            ]
        ),
        .library(
            name: "CoreAIVideoSegmentation",
            targets: [
                "CoreAIVideoSegmenter"
            ]
        ),
        .library(
            name: "CoreAISpeech",
            targets: ["CoreAISpeech"]
        ),
        .library(
            name: "CoreAIObjectDetection",
            targets: [
                "CoreAIObjectDetector"
            ]
        ),
        .library(
            name: "CoreAIEmbeddings",
            targets: ["CoreAIEmbeddings"]
        ),
        .library(
            name: "CoreAIDecisionModels",
            targets: ["CoreAIDecisionModels"]
        ),
    ],
    dependencies: [
        .package(url: "https://github.com/apple/swift-argument-parser", from: "1.2.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.4.0"),
        // Also resolved through swift-transformers (which allows below 4.0). Chat templates need 3.4.0:
        // `| string` writes a mapping as Python's str() does (SmolLM3 lists its tools that way; 2.x
        // wrote keys and strings unquoted), on top of 2.x's stable key order in tojson, loop.previtem
        // and nextitem, tojson written like json.dumps and whitespace control on comment tags.
        .package(url: "https://github.com/huggingface/swift-jinja.git", from: "3.4.0"),
        .package(url: "https://github.com/mlc-ai/xgrammar", exact: "0.2.2"),
        .package(url: "https://github.com/hummingbird-project/hummingbird", exact: "2.22.0"),
    ],
    targets: [
        .target(
            name: "CoreAILanguageModels",
            dependencies: [
                "CoreAIShared",
                "CXGrammar",
                .product(name: "Transformers", package: "swift-transformers"),
                .product(name: "Jinja", package: "swift-jinja"),
            ],
            path: "swift/Sources/CoreAILanguageModels",
            swiftSettings: [
                .define("CXGRAMMAR_IMPORT"),
                .enableUpcomingFeature("MemberImportVisibility"),
                .enableExperimentalFeature("Lifetimes"),
            ],
            linkerSettings: [
                .linkedLibrary("c++")
            ]
        ),
        .target(
            name: "CoreAIImageSegmenter",
            dependencies: ["CoreAIShared"],
            path: "swift/Sources/CoreAIImageSegmenter",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),
        .target(
            name: "CoreAIObjectDetector",
            dependencies: ["CoreAIShared"],
            path: "swift/Sources/CoreAIObjectDetector",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),
        // Embedding models
        .target(
            name: "CoreAIEmbeddings",
            dependencies: [
                "CoreAILMCommon",
                "CoreAIShared",
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            path: "swift/Sources/CoreAIEmbeddings",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),
        // Decision models
        .target(
            name: "CoreAIDecisionModels",
            dependencies: [
                "CoreAIShared",
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            path: "swift/Sources/CoreAIDecisionModels",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),
        .target(
            name: "CoreAIVideoSegmenter",
            dependencies: ["CoreAIShared"],
            path: "swift/Sources/CoreAIVideoSegmenter",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),

        // Shared utilities
        .target(
            name: "CoreAIShared",
            dependencies: [],
            path: "swift/Sources/CoreAIShared",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),

        // Speech recognition library
        .target(
            name: "CoreAISpeech",
            dependencies: [
                "CoreAIShared",
                .product(name: "Transformers", package: "swift-transformers"),
            ],
            path: "swift/Sources/CoreAISpeech",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),

        // Diffusion Pipeline
        .target(
            name: "CoreAIDiffusionPipeline",
            dependencies: [
                "CoreAIShared",
                .product(name: "Transformers", package: "swift-transformers"),
            ],
            path: "swift/Sources/CoreAIDiffusionPipeline",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),

        .target(
            name: "CoreAIVideoDiffusionPipeline",
            dependencies: [
                "CoreAIDiffusionPipeline",
                "CoreAIShared",
                .product(name: "Transformers", package: "swift-transformers"),
            ],
            path: "swift/Sources/CoreAIVideoDiffusionPipeline",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),

        // Shared types for LLM CLI tools (used by both llm-runner and llm-server)
        .target(
            name: "CoreAILMCommon",
            dependencies: [],
            path: "swift/Sources/CoreAILMCommon",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),

        // CXGrammar C bridge
        .target(
            name: "CXGrammar",
            dependencies: [
                .product(name: "XGrammar", package: "xgrammar")
            ],
            path: "swift/Sources/lib/CXGrammar",
            publicHeadersPath: "include"
        ),

        // Memory measurement and options shared by the CLI tools (not itself a tool)
        .target(
            name: "CoreAIMemoryMeasurement",
            dependencies: [
                "CoreAIShared",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "swift/Sources/Tools/CoreAIMemoryMeasurement",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),

        // MARK: Executable targets

        .executableTarget(
            name: "llm-runner",
            dependencies: [
                "CoreAILanguageModels",
                "CoreAIMemoryMeasurement",
                "CoreAIShared",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "swift/Sources/Tools/llm-runner",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),
        .executableTarget(
            name: "llm-server",
            dependencies: [
                "CoreAILanguageModels",
                "CoreAILMCommon",
                "CoreAIMemoryMeasurement",
                "CoreAIShared",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
                .product(name: "Hummingbird", package: "hummingbird"),
                .product(name: "Jinja", package: "swift-jinja"),
            ],
            path: "swift/Sources/Tools/llm-server",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),
        .executableTarget(
            name: "image-segmenter",
            dependencies: [
                "CoreAIImageSegmenter",
                "CoreAIShared",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "swift/Sources/Tools/image-segmenter",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),
        .executableTarget(
            name: "object-detector",
            dependencies: [
                "CoreAIObjectDetector",
                "CoreAIShared",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "swift/Sources/Tools/object-detector",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),
        .executableTarget(
            name: "decision-runner",
            dependencies: [
                "CoreAIDecisionModels",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "swift/Sources/Tools/decision-runner",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),
        .executableTarget(
            name: "video-segmenter",
            dependencies: [
                "CoreAIVideoSegmenter",
                "CoreAIShared",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "swift/Sources/Tools/video-segmenter",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),
        .executableTarget(
            name: "diffusion-runner",
            dependencies: [
                "CoreAIDiffusionPipeline",
                "CoreAIShared",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "swift/Sources/Tools/diffusion-runner",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),
        .executableTarget(
            name: "videodiffusion-runner",
            dependencies: [
                "CoreAIVideoDiffusionPipeline",
                "CoreAIShared",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "swift/Sources/Tools/videodiffusion-runner",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),
        .executableTarget(
            name: "speech-recognizer",
            dependencies: [
                "CoreAISpeech",
                "CoreAIShared",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "swift/Sources/Tools/speech-recognizer",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),

        // Public LLM Benchmark CLI (based on mlx-lm benchmark)
        .executableTarget(
            name: "llm-benchmark",
            dependencies: [
                "CoreAILanguageModels",
                "CoreAIMemoryMeasurement",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "swift/Sources/Tools/benchmark",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),

        // MARK: Test targets

        .target(
            name: "TestUtilities",
            dependencies: [
                .product(name: "Transformers", package: "swift-transformers")
            ],
            path: "swift/Tests/TestUtilities",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),
        .testTarget(
            name: "LanguageModelsTests",
            dependencies: [
                "CoreAILanguageModels",
                "CoreAIShared",
                "TestUtilities",
                .product(name: "Transformers", package: "swift-transformers"),
                .product(name: "Jinja", package: "swift-jinja"),
            ],
            path: "swift/Tests/LanguageModelsTests",
            resources: [
                .copy("Resources/ByteLevelCleanupTokenizer"),
                .copy("Resources/ByteLevelEmojiTokenizer"),
                .copy("Resources/GemmaAddedWhitespaceTokenizer"),
                .copy("Resources/GraphemeByteFallbackTokenizer"),
                .copy("Resources/LlamaStripByteFallbackTokenizer"),
                .copy("Resources/MetaspaceByteFallbackTokenizer"),
                .copy("Resources/MinimalTokenizer"),
                .copy("Resources/QwenSplitTokenizer"),
                .copy("Resources/hybridagent_latent_reasoning.json"),
                .copy("Resources/qwen4_language_metadata.json"),
                .copy("Resources/qwen4_ngram_golden.json"),
                .copy("Resources/qwen4_ngram_hf_golden.json"),
                .copy("Resources/mrope_reference.json"),
            ],
            swiftSettings: [
                .enableExperimentalFeature("Lifetimes")
            ],
            linkerSettings: [
                .linkedLibrary("c++")
            ]
        ),
        .testTarget(
            name: "LLMRunnerTests",
            dependencies: [
                "llm-runner",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "swift/Tests/LLMRunnerTests"
        ),
        .testTarget(
            name: "ImageSegmenterTests",
            dependencies: [
                "CoreAIImageSegmenter",
                "TestUtilities",
            ],
            path: "swift/Tests/ImageSegmenterTests"
        ),
        .testTarget(
            name: "VideoSegmenterTests",
            dependencies: [
                "CoreAIVideoSegmenter",
                "CoreAIShared",
            ],
            path: "swift/Tests/VideoSegmenterTests",
            resources: [
                .copy("Resources/tracking_keys.json")
            ]
        ),
        .testTarget(
            name: "DiffusionPipelineTests",
            dependencies: [
                "CoreAIDiffusionPipeline",
                "CoreAIShared",
                "CoreAIVideoDiffusionPipeline",
                "TestUtilities",
            ],
            path: "swift/Tests/DiffusionPipelineTests"
        ),
        .testTarget(
            name: "ObjectDetectorTests",
            dependencies: ["CoreAIObjectDetector"],
            path: "swift/Tests/ObjectDetectorTests"
        ),
        .testTarget(
            name: "CoreAISharedTests",
            dependencies: ["CoreAIShared", "TestUtilities"],
            path: "swift/Tests/CoreAISharedTests"
        ),
        .testTarget(
            name: "CoreAILMCommonTests",
            dependencies: ["CoreAILMCommon"],
            path: "swift/Tests/CoreAILMCommonTests"
        ),
        .testTarget(
            name: "LLMServerTests",
            dependencies: [
                "llm-server",
                "CoreAILanguageModels",
                "CoreAILMCommon",
                "TestUtilities",
                .product(name: "Hummingbird", package: "hummingbird"),
                .product(name: "Transformers", package: "swift-transformers"),
            ],
            path: "swift/Tests/LLMServerTests"
        ),
        .testTarget(
            name: "GuidedGenerationTests",
            dependencies: [
                "CoreAILanguageModels",
                .product(name: "Transformers", package: "swift-transformers"),
            ],
            path: "swift/Tests/GuidedGenerationTests",
            linkerSettings: [
                .linkedLibrary("c++")
            ]
        ),
        .testTarget(
            name: "EmbeddingsTests",
            dependencies: [
                "CoreAIEmbeddings",
                "CoreAIShared",
            ],
            path: "swift/Tests/EmbeddingsTests",
            resources: [
                .copy("Resources/Bundles")
            ]
        ),
        .testTarget(
            name: "DecisionModelTests",
            dependencies: [
                "CoreAIDecisionModels",
                "CoreAIShared",
            ],
            path: "swift/Tests/DecisionModelTests",
            resources: [
                .copy("Resources/gliner2_5_decide_reference.json")
            ]
        ),
        .testTarget(
            name: "SpeechTests",
            dependencies: [
                "CoreAISpeech",
                "TestUtilities",
            ],
            path: "swift/Tests/SpeechTests"
        ),
    ],
    swiftLanguageModes: [.v6],
    cxxLanguageStandard: .cxx17
)
