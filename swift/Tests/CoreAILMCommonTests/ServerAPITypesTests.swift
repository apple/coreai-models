// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing

@testable import CoreAILMCommon

@Suite("Server API Types")
struct ServerAPITypesTests {
    // MARK: - ChatCompletionRequest Decoding

    @Test("Basic chat request decodes all fields")
    func basicChatRequest() throws {
        let json = """
            {"model":"qwen3","messages":[{"role":"user","content":"Hello"}],"max_tokens":50,"temperature":0.7,"stream":false}
            """.data(using: .utf8)!
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: json)
        #expect(request.model == "qwen3")
        #expect(request.messages.count == 1)
        #expect(request.messages[0].role == "user")
        #expect(request.maxTokens == 50)
        #expect(request.temperature == 0.7)
        #expect(request.stream == false)
    }

    @Test("Stop field as string decodes")
    func stopAsString() throws {
        let json = """
            {"messages":[{"role":"user","content":"Hi"}],"stop":"END"}
            """.data(using: .utf8)!
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: json)
        #expect(request.stop == ["END"])
    }

    @Test("Stop field as array decodes")
    func stopAsArray() throws {
        let json = """
            {"messages":[{"role":"user","content":"Hi"}],"stop":["END","STOP"]}
            """.data(using: .utf8)!
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: json)
        #expect(request.stop == ["END", "STOP"])
    }

    @Test("response_format with json_schema decodes")
    func responseFormatJsonSchema() throws {
        let json = """
            {"messages":[{"role":"user","content":"Hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"person","schema":{"type":"object"}}}}
            """.data(using: .utf8)!
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: json)
        #expect(request.responseFormat?.type == "json_schema")
    }

    @Test("frequency_penalty and presence_penalty decode")
    func penaltiesDecoding() throws {
        let json = """
            {"messages":[{"role":"user","content":"Hi"}],"frequency_penalty":1.5,"presence_penalty":-0.5}
            """.data(using: .utf8)!
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: json)
        #expect(request.frequencyPenalty == 1.5)
        #expect(request.presencePenalty == -0.5)
    }

    @Test("logit_bias object decodes to token-id keyed map")
    func logitBiasDecoding() throws {
        let json = """
            {"messages":[{"role":"user","content":"Hi"}],"logit_bias":{"50256":-100,"1917":12.5}}
            """.data(using: .utf8)!
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: json)
        #expect(request.logitBias?["50256"] == -100)
        #expect(request.logitBias?["1917"] == 12.5)
    }

    @Test("Absent penalty and logit_bias fields default to nil")
    func penaltyFieldsDefaultNil() throws {
        let json = """
            {"messages":[{"role":"user","content":"Hi"}]}
            """.data(using: .utf8)!
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: json)
        #expect(request.frequencyPenalty == nil)
        #expect(request.presencePenalty == nil)
        #expect(request.logitBias == nil)
    }

    @Test("Multimodal message content with image_url")
    func multimodalContent() throws {
        let json = """
            {"messages":[{"role":"user","content":[{"type":"text","text":"What?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,abc"}}]}]}
            """.data(using: .utf8)!
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: json)
        #expect(request.messages.count == 1)
        if case .parts(let parts) = request.messages[0].content {
            #expect(parts.count == 2)
        }
    }

    // MARK: - Response Encoding

    @Test("ChatCompletionResponse encodes required fields")
    func chatResponseEncodes() throws {
        let response = ChatCompletionResponse(
            id: "coreai-1",
            model: "qwen3_4b",
            choices: [
                ChatCompletionResponse.Choice(
                    index: 0,
                    message: ChatCompletionResponse.ResponseMessage(role: "assistant", content: "Hello!"),
                    finishReason: "stop"
                )
            ]
        )
        let data = try JSONEncoder().encode(response)
        let obj = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        #expect(obj["id"] as? String == "coreai-1")
        #expect(obj["object"] as? String == "chat.completion")
        #expect(obj["model"] as? String == "qwen3_4b")
    }

    @Test("ChatCompletionChunk encodes streaming fields")
    func chunkEncodes() throws {
        let chunk = ChatCompletionChunk(
            id: "coreai-1",
            model: "qwen3_4b",
            choices: [
                ChatCompletionChunk.ChunkChoice(
                    index: 0, delta: ChatCompletionChunk.Delta(content: "Hi"), finishReason: nil
                )
            ]
        )
        let data = try JSONEncoder().encode(chunk)
        let obj = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        #expect(obj["object"] as? String == "chat.completion.chunk")
    }

    @Test("ModelsResponse encodes")
    func modelsResponse() throws {
        let response = ModelsResponse(data: [
            ModelsResponse.ModelInfo(id: "qwen3_4b", created: 1_700_000_000, ownedBy: "coreai")
        ])
        let data = try JSONEncoder().encode(response)
        let obj = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let models = (obj["data"] as? [[String: Any]]) ?? []
        #expect(models.count == 1)
        #expect(models[0]["id"] as? String == "qwen3_4b")
    }

    @Test("ModelInfo lists vision only for a model that accepts image input", arguments: [false, true])
    func modelCapabilities(vision: Bool) throws {
        let info = ModelsResponse.ModelInfo(
            id: "m", created: 0, ownedBy: "coreai", capabilities: ModelsResponse.ModelInfo.capabilities(vision: vision))
        let obj = try JSONSerialization.jsonObject(with: JSONEncoder().encode(info)) as! [String: Any]
        #expect(obj["capabilities"] as? [String] == (vision ? ["completion", "vision"] : ["completion"]))
    }

    @Test("HealthResponse and ReadyResponse encode modalities")
    func modalities() throws {
        let health = HealthResponse(status: "ok", modalities: Modalities(vision: true))
        let ready = ReadyResponse(
            status: "ready", model: "m", maxContextLength: 4096, busy: false,
            cache: .init(usedTokens: 0, maxTokens: 4096, utilization: 0), toolCalling: false,
            modalities: Modalities(vision: true))
        for data in [try JSONEncoder().encode(health), try JSONEncoder().encode(ready)] {
            let obj = try JSONSerialization.jsonObject(with: data) as! [String: Any]
            #expect(obj["modalities"] as? [String: Bool] == ["vision": true])
        }
    }

    @Test("ErrorResponse encodes")
    func errorResponse() throws {
        let response = ErrorResponse(error: ErrorResponse.ErrorDetail(message: "bad request", type: "invalid_request"))
        let data = try JSONEncoder().encode(response)
        let obj = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let err = obj["error"] as! [String: Any]
        #expect(err["message"] as? String == "bad request")
    }

    // MARK: - Stats Response

    @Test("ServerStatsResponse encodes snake_case keys")
    func statsResponseEncodes() throws {
        let stats = ServerStatsResponse(
            totalRequests: 10, totalPromptTokens: 500, totalGenTokens: 200,
            avgPrefillTokPerSec: 1000.0, avgDecodeTokPerSec: 50.0,
            prefixHitRate: 0.8, prefixHits: 8, prefixMisses: 2,
            totalToolCalls: 3, topTools: [ToolCallStat(name: "get_weather", count: 3)]
        )
        let data = try JSONEncoder().encode(stats)
        let obj = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        #expect(obj["total_requests"] as? Int == 10)
        #expect(obj["avg_prefill_tok_per_sec"] as? Double == 1000.0)
        #expect(obj["prefix_hit_rate"] as? Double == 0.8)
        #expect(obj["total_tool_calls"] as? Int == 3)
        let tools = obj["top_tools"] as? [[String: Any]]
        #expect(tools?.count == 1)
        #expect(tools?[0]["name"] as? String == "get_weather")
    }

    @Test("ServerStatsResponse round-trips through JSON")
    func statsResponseRoundTrip() throws {
        let stats = ServerStatsResponse(
            totalRequests: 5, totalPromptTokens: 100, totalGenTokens: 50,
            avgPrefillTokPerSec: 500.0, avgDecodeTokPerSec: 25.0,
            prefixHitRate: 0.6, prefixHits: 3, prefixMisses: 2
        )
        let data = try JSONEncoder().encode(stats)
        let decoded = try JSONDecoder().decode(ServerStatsResponse.self, from: data)
        #expect(decoded.totalRequests == 5)
        #expect(decoded.prefixHitRate == 0.6)
        #expect(decoded.totalToolCalls == 0)
        #expect(decoded.topTools == nil)
    }

    @Test("ServerStatsResponse decodes from external JSON")
    func statsResponseDecodes() throws {
        let json = """
            {"total_requests":3,"total_prompt_tokens":100,"total_gen_tokens":50,
             "avg_prefill_tok_per_sec":500,"avg_decode_tok_per_sec":25,
             "prefix_hit_rate":0.5,"prefix_hits":1,"prefix_misses":1,
             "total_tool_calls":0}
            """.data(using: .utf8)!
        let stats = try JSONDecoder().decode(ServerStatsResponse.self, from: json)
        #expect(stats.totalRequests == 3)
        #expect(stats.avgDecodeTokPerSec == 25.0)
    }

    // MARK: - Ready Response

    @Test("ReadyResponse encodes with nested cache status")
    func readyResponseEncodes() throws {
        let ready = ReadyResponse(
            status: "ready", model: "qwen3-4b", maxContextLength: 32768,
            busy: false,
            cache: .init(usedTokens: 1024, maxTokens: 32768, utilization: 0.03125),
            toolCalling: true
        )
        let data = try JSONEncoder().encode(ready)
        let obj = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        #expect(obj["status"] as? String == "ready")
        #expect(obj["model"] as? String == "qwen3-4b")
        #expect(obj["max_context_length"] as? Int == 32768)
        #expect(obj["busy"] as? Bool == false)
        #expect(obj["tool_calling"] as? Bool == true)
        let cache = obj["cache"] as? [String: Any]
        #expect(cache?["used_tokens"] as? Int == 1024)
        #expect(cache?["max_tokens"] as? Int == 32768)
        #expect(cache?["utilization"] as? Double == 0.03125)
    }

    @Test("ReadyResponse encodes estimated memory and batching, and omits them when absent")
    func readyResponseEstimatedMemoryAndBatching() throws {
        let cache = ReadyResponse.CacheStatus(usedTokens: 0, maxTokens: 4096, utilization: 0)
        let full = ReadyResponse(
            status: "ready", model: "m", maxContextLength: 4096, busy: true, cache: cache, toolCalling: false,
            estimatedMemory: .init(kvCacheMB: 112, batchKVCacheMB: 896, logitsScratchMB: 4.5),
            batching: .init(concurrentRequests: 4, active: 2, queued: 1))
        let obj = try JSONSerialization.jsonObject(with: JSONEncoder().encode(full)) as! [String: Any]
        let memory = obj["estimated_memory"] as? [String: Any]
        #expect(memory?["kv_cache_mb"] as? Double == 112)
        #expect(memory?["batch_kv_cache_mb"] as? Double == 896)
        #expect(memory?["logits_scratch_mb"] as? Double == 4.5)
        let batching = obj["batching"] as? [String: Any]
        #expect(batching?["concurrent_requests"] as? Int == 4)
        #expect(batching?["active"] as? Int == 2)
        #expect(batching?["queued"] as? Int == 1)

        let bare = ReadyResponse(
            status: "ready", model: "m", maxContextLength: 4096, busy: false, cache: cache, toolCalling: false)
        let bareObj = try JSONSerialization.jsonObject(with: JSONEncoder().encode(bare)) as! [String: Any]
        #expect(bareObj["estimated_memory"] == nil)
        #expect(bareObj["batching"] == nil)
    }

    @Test("ReadyResponse encodes measured memory, and its refusal only while refusing")
    func readyResponseMemory() throws {
        let cache = ReadyResponse.CacheStatus(usedTokens: 0, maxTokens: 4096, utilization: 0)
        func encoded(refusing: String?) throws -> [String: Any]? {
            let ready = ReadyResponse(
                status: "ready", model: "m", maxContextLength: 4096, busy: false, cache: cache, toolCalling: false,
                deviceMemory: .init(
                    metalAllocatedMB: 9000, recommendedMB: 12000, footprintMB: 8000, mappedMB: 3000,
                    refusing: refusing))
            let obj = try JSONSerialization.jsonObject(with: JSONEncoder().encode(ready)) as! [String: Any]
            return obj["device_memory"] as? [String: Any]
        }
        let serving = try encoded(refusing: nil)
        #expect(serving?["metal_allocated_mb"] as? Double == 9000)
        #expect(serving?["recommended_mb"] as? Double == 12000)
        #expect(serving?["footprint_mb"] as? Double == 8000)
        #expect(serving?["mapped_mb"] as? Double == 3000)
        #expect(serving?["refusing"] == nil)
        #expect(try encoded(refusing: "past the line")?["refusing"] as? String == "past the line")
    }

    @Test("ReadyResponse round-trips through JSON")
    func readyResponseRoundTrip() throws {
        let ready = ReadyResponse(
            status: "ready", model: "test-model", maxContextLength: 4096,
            busy: true,
            cache: .init(usedTokens: 2048, maxTokens: 4096, utilization: 0.5),
            toolCalling: false
        )
        let data = try JSONEncoder().encode(ready)
        let decoded = try JSONDecoder().decode(ReadyResponse.self, from: data)
        #expect(decoded.status == "ready")
        #expect(decoded.busy == true)
        #expect(decoded.cache.usedTokens == 2048)
        #expect(decoded.cache.utilization == 0.5)
        #expect(decoded.toolCalling == false)
    }

    @Test("ReadyResponse decodes from external JSON")
    func readyResponseDecodes() throws {
        let json = """
            {"status":"ready","model":"qwen3","max_context_length":8192,
             "busy":false,"cache":{"used_tokens":0,"max_tokens":8192,"utilization":0.0},
             "tool_calling":true}
            """.data(using: .utf8)!
        let ready = try JSONDecoder().decode(ReadyResponse.self, from: json)
        #expect(ready.model == "qwen3")
        #expect(ready.maxContextLength == 8192)
        #expect(ready.cache.usedTokens == 0)
        #expect(ready.toolCalling == true)
    }

    @Test("stream_options decodes into includeUsage, null is the same as absent, and other non-objects are refused")
    func streamOptionsDecode() throws {
        let on = try JSONDecoder().decode(
            ChatCompletionRequest.self,
            from: Data(#"{"messages":[],"stream":true,"stream_options":{"include_usage":true}}"#.utf8))
        #expect(on.includeUsage == true)
        let empty = try JSONDecoder().decode(
            ChatCompletionRequest.self, from: Data(#"{"messages":[],"stream":true,"stream_options":{}}"#.utf8))
        #expect(empty.includeUsage == false)
        let absent = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(#"{"messages":[]}"#.utf8))
        #expect(absent.includeUsage == nil)
        // OpenAI's schema allows null, and clients such as the openai Python SDK can send it.
        for stream in ["true", "false"] {
            let null = try JSONDecoder().decode(
                ChatCompletionRequest.self,
                from: Data(#"{"messages":[],"stream":\#(stream),"stream_options":null}"#.utf8))
            #expect(null.includeUsage == nil)
        }
        #expect(throws: DecodingError.self) {
            try JSONDecoder().decode(
                ChatCompletionRequest.self, from: Data(#"{"messages":[],"stream_options":true}"#.utf8))
        }
    }
}
