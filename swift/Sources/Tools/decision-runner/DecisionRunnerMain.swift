// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import ArgumentParser
import CoreAIDecisionModels
import CoreAIShared
import Foundation

@main
struct DecisionRunnerCLI: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "decision-runner",
        abstract: "Run a decision bundle (GLiNER2.5-Decide) on a text and print each task's label probabilities.",
        discussion: """
            --tasks (or --tasks-file) is a JSON array of tasks:
              [{"name": "sentiment", "labels": ["positive", "negative", "neutral"]},
               {"name": "topics", "labels": ["billing", "shipping"], "multi_label": true,
                "threshold": 0.4, "prompt": "Which topics does the message raise?",
                "descriptions": {"billing": "charges, refunds or invoices"}}]
            The output is JSON: {"dropped_words", "tasks": [{"task", "selected", "probabilities"}]}.
            """
    )

    @Option(name: .long, help: "Path to the decision bundle directory.")
    var bundle: String

    @Option(name: .long, help: "The text to classify.")
    var text: String?

    @Option(name: .long, help: "A file holding the text to classify, instead of --text.")
    var textFile: String?

    @Option(name: .long, help: "The tasks as JSON.")
    var tasks: String?

    @Option(name: .long, help: "A file holding the tasks as JSON, instead of --tasks.")
    var tasksFile: String?

    @Option(name: .long, help: "Compute unit, one of the bundle's. Defaults to the bundle's first.")
    var computeUnit: DecisionComputeUnit?

    @Option(name: .long, help: "Time this many runs of the request after one warm-up and print the median.")
    var repeats: Int = 0

    @Flag(name: .long, help: "Print progress and timing details to standard error.")
    var verbose: Bool = false

    func run() async throws {
        CLILogger.level = verbose ? 1 : 0
        let text = try Self.value(self.text, file: textFile, name: "text")
        let tasks = try JSONDecoder().decode(
            [DecisionTask].self, from: Data(Self.value(self.tasks, file: tasksFile, name: "tasks").utf8))
        let url = URL(fileURLWithPath: (bundle as NSString).expandingTildeInPath, isDirectory: true)
        let loadStart = ContinuousClock.now
        let model = try await CoreAIDecisionModel(resourcesAt: url, computeUnit: computeUnit)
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

        CLILogger.log(
            "\(model.name) on \(model.computeUnit.rawValue): load + first request \(Self.ms(firstRun)) ms",
            component: "decision-runner")
        guard repeats > 0 else { return }
        var times: [Double] = []
        for _ in 0..<repeats {
            let start = ContinuousClock.now
            _ = try await model.classify(text, tasks: tasks)
            times.append(Self.ms(ContinuousClock.now - start))
        }
        times.sort()
        CLILogger.log(
            String(format: "median of %d: %.2f ms", repeats, times[times.count / 2]), component: "decision-runner",
            level: 0)
    }

    /// `value`, or the contents of `file`; exactly one of the two must be given.
    static func value(_ value: String?, file: String?, name: String) throws -> String {
        switch (value, file) {
        case (let value?, nil): return value
        case (nil, let file?):
            return try String(contentsOfFile: (file as NSString).expandingTildeInPath, encoding: .utf8)
        case (nil, nil): throw ValidationError("pass --\(name) or --\(name)-file")
        case (_?, _?): throw ValidationError("pass --\(name) or --\(name)-file, not both")
        }
    }

    static func ms(_ duration: Duration) -> Double {
        Double(duration.components.seconds) * 1000 + Double(duration.components.attoseconds) / 1e15
    }
}

extension DecisionComputeUnit: ExpressibleByArgument {
    /// `gpu` or `neural_engine`; `neural-engine` is accepted too.
    public init?(argument: String) {
        self.init(rawValue: argument.replacingOccurrences(of: "-", with: "_"))
    }
}
