// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import ArgumentParser
import CoreAIDecisionModels
import Foundation

@main
struct DecisionRunnerCLI: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "decision-runner",
        abstract: "Run a decision bundle (GLiNER2.5-Decide) on a text and print each task's label probabilities.",
        discussion: """
            --tasks is a JSON array of tasks (or @path to a file holding one):
              [{"name": "sentiment", "labels": ["positive", "negative", "neutral"]},
               {"name": "topics", "labels": ["billing", "shipping"], "multi_label": true,
                "threshold": 0.4, "prompt": "Which topics does the message raise?",
                "descriptions": {"billing": "charges, refunds or invoices"}}]
            The output is JSON: {"dropped_words", "tasks": [{"task", "selected", "probabilities"}]}.
            """
    )

    @Option(name: .long, help: "Path to the decision bundle directory.")
    var bundle: String

    @Option(name: .long, help: "The text to classify (or @path to a file holding it).")
    var text: String

    @Option(name: .long, help: "The tasks as JSON (or @path to a file holding them).")
    var tasks: String

    @Option(name: .long, help: "Compute unit: gpu or neural_engine. Defaults to the bundle's.")
    var computeUnit: String?

    @Option(name: .long, help: "Time this many runs of the request after one warm-up and print the median.")
    var repeats: Int = 0

    func run() async throws {
        let unit = try computeUnit.map { name in
            guard let unit = DecisionComputeUnit(rawValue: name.replacingOccurrences(of: "-", with: "_")) else {
                throw ValidationError("--compute-unit must be gpu or neural_engine, got '\(name)'")
            }
            return unit
        }
        let text = try Self.read(self.text)
        let tasks = try JSONDecoder().decode([DecisionTask].self, from: Data(Self.read(self.tasks).utf8))
        let url = URL(fileURLWithPath: (bundle as NSString).expandingTildeInPath, isDirectory: true)
        let loadStart = ContinuousClock.now
        let model = try await CoreAIDecisionModel(resourcesAt: url, computeUnit: unit)
        let result = try await model.classify(text, tasks: tasks)
        let firstRun = ContinuousClock.now - loadStart

        let output: [String: Any] = [
            "dropped_words": result.droppedWords,
            "tasks": result.tasks.map { task in
                [
                    "task": task.task,
                    "selected": task.selected,
                    "probabilities": task.probabilities.map { ["label": $0.label, "probability": $0.probability] },
                ] as [String: Any]
            },
        ]
        let data = try JSONSerialization.data(withJSONObject: output, options: [.prettyPrinted, .sortedKeys])
        print(String(decoding: data, as: UTF8.self))

        Self.log("\(model.name) on \(model.computeUnit.rawValue): load + first request \(Self.ms(firstRun)) ms")
        guard repeats > 0 else { return }
        var times: [Double] = []
        for _ in 0..<repeats {
            let start = ContinuousClock.now
            _ = try await model.classify(text, tasks: tasks)
            times.append(Self.ms(ContinuousClock.now - start))
        }
        times.sort()
        Self.log(String(format: "median of %d: %.2f ms", repeats, times[times.count / 2]))
    }

    /// `value`, or the contents of the file it names when it starts with `@`.
    static func read(_ value: String) throws -> String {
        guard value.hasPrefix("@") else { return value }
        let path = (String(value.dropFirst()) as NSString).expandingTildeInPath
        return try String(contentsOfFile: path, encoding: .utf8)
    }

    /// Writes a line to standard error, keeping standard output to the JSON result.
    static func log(_ line: String) {
        FileHandle.standardError.write(Data((line + "\n").utf8))
    }

    static func ms(_ duration: Duration) -> Double {
        Double(duration.components.seconds) * 1000 + Double(duration.components.attoseconds) / 1e15
    }
}
