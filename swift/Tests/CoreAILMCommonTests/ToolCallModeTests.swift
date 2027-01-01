// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing

@testable import CoreAILMCommon

private let weatherTool =
    #"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}"#
private let timeTool =
    #"{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{"timezone":{"type":"string"}},"required":["timezone"]}}}"#

/// The forced schema of get_weather.
private let optionWeather =
    #"{"type":"object","properties":{"name":{"const":"get_weather"},"arguments":{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"}},"required":["name","arguments"],"additionalProperties":false}"#

/// A request with one user message and `extra` fields (each prefixed with a comma).
private func request(_ extra: String) throws -> ChatCompletionRequest {
    try JSONDecoder().decode(
        ChatCompletionRequest.self,
        from: Data(#"{"messages":[{"role":"user","content":"Hi"}]\#(extra)}"#.utf8))
}

private func tools(_ list: String...) -> String {
    #","tools":["# + list.joined(separator: ",") + "]"
}

/// The message of the `ServerError.badRequest` that `body` throws, or nil when it does not throw one.
private func refusal<T>(_ body: () throws -> T) -> String? {
    do {
        _ = try body()
        return nil
    } catch ServerError.badRequest(let message) {
        return message
    } catch {
        return "not a badRequest: \(error)"
    }
}

@Suite("tool_choice and parallel_tool_calls")
struct ToolCallModeTests {
    @Test("A request with no tools has no tool-call mode, whatever tool_choice says")
    func noTools() throws {
        #expect(try request("").toolCallMode() == .noTools)
        #expect(try request(#","tool_choice":"auto""#).toolCallMode() == .noTools)
        #expect(try request(#","tool_choice":"none""#).toolCallMode() == .noTools)
        #expect(try request(#","tools":[],"tool_choice":"auto""#).toolCallMode() == .noTools)
    }

    @Test("Auto and none with tools choose the parse modes")
    func autoAndNone() throws {
        #expect(try request(tools(weatherTool)).toolCallMode() == .auto(parallel: true))
        #expect(
            try request(tools(weatherTool) + #","tool_choice":"auto","parallel_tool_calls":false"#).toolCallMode()
                == .auto(parallel: false))
        #expect(try request(tools(weatherTool) + #","tool_choice":"none""#).toolCallMode() == .disabled)
    }

    @Test("A named function's forced schema: the name as a constant, then the parameters as arguments")
    func namedSchema() throws {
        // One exact string documents the shape; ToolChoiceTests checks every shape through the grammar.
        let named = #","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#
        #expect(try request(tools(weatherTool, timeTool) + named).toolCallMode() == .forced(schema: optionWeather))
    }

    @Test("A request decoded with its text keeps the parameters' key order in the forced schema, $defs included")
    func clientsKeyOrder() throws {
        let tool =
            ##"{"type":"function","function":{"name":"search","parameters":{"type":"object","properties":{"query":{"type":"string"},"limit":{"$ref":"#/$defs/Limit"}},"required":["query","limit"],"$defs":{"Limit":{"type":"integer","minimum":1,"maximum":2.5}}}}}"##
        func body(_ tools: String) -> Data {
            Data(
                ##"{"messages":[{"role":"user","content":"Hi"}],"tools":[\##(tools)],"tool_choice":"required","parallel_tool_calls":false}"##
                    .utf8)
        }
        let written =
            ##"{"type":"object","properties":{"name":{"const":"search"},"arguments":{"type":"object","properties":{"query":{"type":"string"},"limit":{"$ref":"#/$defs/tool0_Limit"}},"required":["query","limit"]}},"required":["name","arguments"],"additionalProperties":false,"$defs":{"tool0_Limit":{"type":"integer","minimum":1,"maximum":2.5}}}"##
        #expect(try ChatCompletionRequest(json: body(tool)).toolCallMode() == .forced(schema: written))

        // Without the text the keys are sorted, as the prompt then has them.
        let sorted =
            ##"{"type":"object","properties":{"name":{"const":"search"},"arguments":{"properties":{"limit":{"$ref":"#/$defs/tool0_Limit"},"query":{"type":"string"}},"required":["query","limit"],"type":"object"}},"required":["name","arguments"],"additionalProperties":false,"$defs":{"tool0_Limit":{"maximum":2.5,"minimum":1,"type":"integer"}}}"##
        #expect(
            try JSONDecoder().decode(ChatCompletionRequest.self, from: body(tool)).toolCallMode()
                == .forced(schema: sorted))

        // One tool that repeats a key sorts them all, in the schema as in the prompt.
        let repeats = #"{"type":"function","function":{"name":"b","parameters":{"x":1,"x":1}}}"#
        let schema = try #require(
            try ChatCompletionRequest(json: body(tool + "," + repeats)).toolCallMode().forcedSchema)
        #expect(schema.contains(##""arguments":{"properties":{"limit":{"$ref":"#/$defs/tool0_Limit"},"query""##))
    }

    @Test("A tool without parameters, or with an empty object, takes an empty arguments object")
    func emptyParameters() throws {
        let expected =
            #"{"type":"object","properties":{"name":{"const":"ping"},"arguments":{"type":"object"}},"required":["name","arguments"],"additionalProperties":false}"#
        let named = #","tool_choice":{"type":"function","function":{"name":"ping"}}"#
        let bare = #"{"type":"function","function":{"name":"ping"}}"#
        let empty = #"{"type":"function","function":{"name":"ping","parameters":{}}}"#
        #expect(try request(tools(bare) + named).toolCallMode() == .forced(schema: expected))
        #expect(try request(tools(empty) + named).toolCallMode() == .forced(schema: expected))
    }

    @Test("Refusals are bad requests, and say what is wrong")
    func refusals() throws {
        let required = #","tool_choice":"required""#
        let named =
            #","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#
        let jsonSchema =
            #","response_format":{"type":"json_schema","json_schema":{"name":"p","schema":{"type":"object"}}}"#
        let jsonObject = #","response_format":{"type":"json_object"}"#

        #expect(refusal { try request(required).toolCallMode() }?.contains("needs at least one tool") == true)
        #expect(refusal { try request(named).toolCallMode() }?.contains("has no tools") == true)

        let unknown = tools(weatherTool, timeTool) + #","tool_choice":{"type":"function","function":{"name":"nope"}}"#
        let unknownMessage = refusal { try request(unknown).toolCallMode() } ?? ""
        #expect(unknownMessage.contains("nope") && unknownMessage.contains("get_weather, get_time"))

        // A forced call's schema takes precedence over response_format, as OpenAI and vLLM allow both.
        #expect(refusal { try request(tools(weatherTool) + required + jsonSchema).toolCallMode() } == nil)
        #expect(refusal { try request(tools(weatherTool) + required + jsonObject).toolCallMode() } == nil)
        let withRaw = refusal { try request(tools(weatherTool) + named + #","raw":true"#).toolCallMode() }
        #expect(withRaw?.contains("raw") == true)

        let image = try JSONDecoder().decode(
            ChatCompletionRequest.self,
            from: Data(
                #"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}],"tools":[\#(weatherTool)],"tool_choice":"required"}"#
                    .utf8))
        #expect(refusal { try image.toolCallMode() }?.contains("image input") == true)

        let stringParameters =
            #"{"type":"function","function":{"name":"get_weather","parameters":"x"}}"#
        let notObject = refusal { try request(tools(stringParameters) + named).toolCallMode() }
        #expect(notObject?.contains("not a JSON object") == true)

        let arrayParameters =
            #"{"type":"function","function":{"name":"get_weather","parameters":{"type":"array","items":{"type":"string"}}}}"#
        let notObjectSchema = refusal { try request(tools(arrayParameters) + named).toolCallMode() }
        #expect(notObjectSchema?.contains("must be an object schema") == true)
    }

    @Test("A tool's $defs move to the root of the forced schema, under its index, and its $refs follow")
    func definitionsMoveToTheRoot() throws {
        let cityTool =
            ##"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"$ref":"#/$defs/City"}},"$defs":{"City":{"type":"string"}}}}}"##
        func schema(_ extra: String) throws -> [String: Any] {
            let mode = try request(tools(timeTool, cityTool) + extra).toolCallMode()
            let json = try #require(mode.forcedSchema)
            return try #require(try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        }
        let named = try schema(#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#)
        #expect((named["$defs"] as? [String: Any])?.keys.sorted() == ["tool1_City"])
        let arguments = try #require(
            ((named["properties"] as? [String: Any])?["arguments"] as? [String: Any]))
        #expect(arguments["$defs"] == nil)
        #expect(
            ((arguments["properties"] as? [String: Any])?["city"] as? [String: Any])?["$ref"] as? String
                == "#/$defs/tool1_City")

        // Several tools inside an array of anyOf: the definitions still sit at the root.
        let required = try schema(#","tool_choice":"required""#)
        #expect(required["type"] as? String == "array")
        #expect((required["$defs"] as? [String: Any])?.keys.sorted() == ["tool1_City"])

        // `definitions`, a `$defs` entry named like the root copy, and a ref to the parameters themselves get
        // three distinct names.
        let mixed =
            ##"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"a":{"$ref":"#/definitions/City"},"b":{"$ref":"#/$defs/City"},"c":{"$ref":"#"}},"$defs":{"City":{"type":"string"}},"definitions":{"City":{"type":"integer"}}}}}"##
        let mode = try request(tools(mixed) + #","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#)
            .toolCallMode()
        let json = try #require(mode.forcedSchema)
        let root = try #require(try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        #expect((root["$defs"] as? [String: Any])?.keys.sorted() == ["tool0", "tool0-City", "tool0_City"])
        #expect(json.contains(##""$ref":"#/$defs/tool0-City""##) && json.contains(##""$ref":"#/$defs/tool0_City""##))
        #expect(json.contains(##""$ref":"#/$defs/tool0""##))
    }
}
