// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import FoundationModels

/// A FoundationModels `Tool` as the latent-reasoning decoder calls it: by name, with the arguments
/// as `GeneratedContent`, returning the observation text.
///
/// Only tools whose `Output` is `String` can be boxed, so the observation is exactly the tool's
/// output with no rendering step in between.
package struct LatentReasoningTool: Sendable {
    package let name: String
    private let invoke: @Sendable (GeneratedContent) async throws -> String

    package init<T: Tool>(_ tool: T) where T.Output == String {
        name = tool.name
        invoke = { content in try await tool.call(arguments: T.Arguments(content)) }
    }

    /// Converts `arguments` to the tool's `Arguments` and calls it; conversion errors are thrown.
    package func call(_ arguments: GeneratedContent) async throws -> String {
        try await invoke(arguments)
    }
}

// MARK: - Python

/// The `python` tool: runs code in a separate interpreter with a timeout and an output cap and
/// returns the model-visible output; port of the reference implementation's `tools/python_tool.py`.
///
/// Each call is sandboxed: the interpreter runs in a fresh temporary directory (its working
/// directory, `HOME`, and `TMPDIR`), deleted when the call returns, with an allow-listed environment
/// (``environment(home:parent:)``) instead of the caller's, so the code cannot read the caller's
/// secrets or files in its working directory. It is not a full sandbox: the code runs as the user
/// and can reach the file system and network.
///
/// Failures (a timeout, an output limit, a nonzero exit, an interpreter that does not start) are
/// returned as the observation text the model is trained on, never thrown.
///
/// Differences from the reference: no `RLIMIT_AS` bound (setting it fails on macOS), and on timeout
/// or an output limit only the interpreter process is killed, not its process group.
package struct PythonInterpreterTool: Tool {
    package let name = "python"
    package let description = "Runs Python 3 code and returns its output (a trailing bare expression is printed)."

    @Generable
    package struct Arguments {
        @Guide(description: "Python 3 source code to run.")
        package var code: String

        package init(code: String) {
            self.code = code
        }
    }

    /// The interpreter, chosen by the caller (the library reads no environment for it).
    package let pythonPath: String
    package let timeout: Double
    package let maxOutputChars: Int

    package init(pythonPath: String, timeout: Double = 120, maxOutputChars: Int = 2_000) {
        self.pythonPath = pythonPath
        self.timeout = timeout
        self.maxOutputChars = maxOutputChars
    }

    package func call(arguments: Arguments) async throws -> String {
        await execute(arguments.code)
    }

    /// The interpreter's whole environment: a fixed `PATH`, the parent's `LANG` and `LC_ALL` (else
    /// `en_US.UTF-8`), `HOME` and `TMPDIR` set to the call's directory, and no bytecode or user
    /// site-packages. Nothing else is inherited.
    package static func environment(home: String, parent: [String: String]) -> [String: String] {
        [
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "LANG": parent["LANG"] ?? "en_US.UTF-8",
            "LC_ALL": parent["LC_ALL"] ?? "en_US.UTF-8",
            "HOME": home,
            "TMPDIR": home,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        ]
    }

    /// The reference bootstrap with the `RLIMIT_AS` block (lines 7–25) replaced by the reference's
    /// `_preprocess_code` (wrap a trailing bare expression in `print`) in as many lines, so
    /// traceback line numbers match the reference's.
    static let bootstrap = #"""

        import resource
        import sys

        limit_bytes = int(sys.argv[1])
        source = sys.argv[2]
        effective_limit = limit_bytes
        try:
            import ast as _hybrid_ast
            _tree = _hybrid_ast.parse(source)
            if _tree.body:
                _last = _tree.body[-1]
                if isinstance(_last, _hybrid_ast.Expr):
                    _is_print = (
                        isinstance(_last.value, _hybrid_ast.Call)
                        and isinstance(_last.value.func, _hybrid_ast.Name)
                        and _last.value.func.id == "print"
                    )
                    if not _is_print:
                        _tree.body[-1] = _hybrid_ast.Expr(value=_hybrid_ast.Call(
                            func=_hybrid_ast.Name(id="print", ctx=_hybrid_ast.Load()),
                            args=[_last.value], keywords=[]))
                        source = _hybrid_ast.unparse(_tree)
        except Exception:
            pass

        # Match the useful parts of ``python -c`` for user code.
        sys.argv[:] = ["-c"]
        def _execute_user_code(source_text, memory_limit):
            # Keep diagnostic references in function locals so generated code cannot
            # accidentally replace them through globals before raising MemoryError.
            import sys as diagnostic_sys

            try:
                # Execute in the real __main__ module, just like ``python -c``.  A
                # detached dict breaks pickle/multiprocessing lookup for user-defined
                # functions and classes whose ``__module__`` is "__main__".
                exec(
                    compile(source_text, "<python-tool>", "exec"),
                    globals(),
                    globals(),
                )
            except MemoryError:
                print(
                    f"MemoryLimitExceeded: Python exceeded its {memory_limit} byte "
                    "address-space limit",
                    file=diagnostic_sys.stderr,
                    flush=True,
                )
                raise SystemExit(137)


        _execute_user_code(source, effective_limit)

        """#

    /// Reference default `memory_limit_gb=16`, passed through for the MemoryError notice.
    static let memoryLimitBytes = 16 * 1024 * 1024 * 1024

    package func execute(_ code: String) async -> String {
        await withCheckedContinuation { continuation in
            DispatchQueue.global().async {
                continuation.resume(returning: run(code))
            }
        }
    }

    /// Captured output of one stream within the shared character and byte budgets.
    private final class Capture: @unchecked Sendable {
        let lock = NSLock()
        var raw = [Data(), Data()]  // stdout, stderr
        var parts = ["", ""]
        var charCount = 0
        var rawCount = 0
        var closed = [false, false]
        var limitReason: String?
    }

    /// The scalars of `bytes` without a trailing, incomplete UTF-8 sequence: a character split
    /// across chunks is decoded once its last byte arrives, not as U+FFFD before.
    static func completeScalars(_ bytes: Data) -> String.UnicodeScalarView {
        let count = bytes.count
        var lead = count - 1
        while lead >= 0, count - lead < 4, bytes[bytes.startIndex + lead] & 0xC0 == 0x80 { lead -= 1 }
        var complete = count
        if lead >= 0 {
            let b = bytes[bytes.startIndex + lead]
            let length = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1
            if lead + length > count { complete = lead }
        }
        return String(decoding: bytes.prefix(complete), as: UTF8.self).unicodeScalars
    }

    func run(_ code: String) -> String {
        let maxOutputBytes = max(4_096, maxOutputChars * 4)
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        } catch {
            return String("Error: could not start Python process: \(error)".prefix(maxOutputChars))
        }
        defer { try? FileManager.default.removeItem(at: directory) }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: pythonPath)
        process.arguments = ["-c", Self.bootstrap, String(Self.memoryLimitBytes), code]
        process.currentDirectoryURL = directory
        process.environment = Self.environment(home: directory.path, parent: ProcessInfo.processInfo.environment)
        process.standardInput = FileHandle.nullDevice
        let pipes = [Pipe(), Pipe()]
        process.standardOutput = pipes[0]
        process.standardError = pipes[1]

        let capture = Capture()
        let maxChars = maxOutputChars
        for (stream, pipe) in pipes.enumerated() {
            pipe.fileHandleForReading.readabilityHandler = { handle in
                let chunk = handle.availableData
                capture.lock.lock()
                defer { capture.lock.unlock() }
                if chunk.isEmpty {
                    capture.closed[stream] = true
                    handle.readabilityHandler = nil
                    return
                }
                guard capture.limitReason == nil else { return }
                let kept = chunk.prefix(max(0, maxOutputBytes - capture.rawCount))
                capture.rawCount += kept.count
                if !kept.isEmpty {
                    // Re-decode the stream so a character split across chunks is counted once.
                    let before = Self.completeScalars(capture.raw[stream]).count
                    capture.raw[stream].append(kept)
                    let decoded = Self.completeScalars(capture.raw[stream])
                    let newScalars = decoded.count - before
                    let remaining = maxChars - capture.charCount
                    if remaining > 0 {
                        let take = min(newScalars, remaining)
                        let tail = decoded.suffix(newScalars).prefix(take)
                        capture.parts[stream] += String(String.UnicodeScalarView(tail))
                        capture.charCount += take
                    }
                    if newScalars > remaining {
                        capture.limitReason = "decoded output exceeded \(maxChars) characters"
                    }
                }
                if chunk.count > kept.count {
                    capture.limitReason = "raw stdout+stderr exceeded \(maxOutputBytes) bytes"
                }
            }
        }

        do {
            try process.run()
        } catch {
            return String("Error: could not start Python process: \(error)".prefix(maxOutputChars))
        }

        let deadline = Date().addingTimeInterval(timeout)
        var timedOut = false
        var leaderExitedAt: Date?
        while true {
            capture.lock.lock()
            let limitHit = capture.limitReason != nil
            let allClosed = capture.closed.allSatisfy { $0 }
            capture.lock.unlock()
            if limitHit { break }
            let now = Date()
            if now >= deadline {
                timedOut = true
                break
            }
            if !process.isRunning {
                if allClosed { break }
                if leaderExitedAt == nil { leaderExitedAt = now }
                if now.timeIntervalSince(leaderExitedAt!) >= 0.25 { break }
            }
            Thread.sleep(forTimeInterval: 0.005)
        }
        if process.isRunning {
            kill(process.processIdentifier, SIGKILL)
        }
        process.waitUntilExit()
        for pipe in pipes { pipe.fileHandleForReading.readabilityHandler = nil }

        capture.lock.lock()
        let stdout = capture.parts[0].trimmingCharacters(in: .whitespacesAndNewlines)
        let stderr = capture.parts[1].trimmingCharacters(in: .whitespacesAndNewlines)
        let limitReason = capture.limitReason
        capture.lock.unlock()

        if let limitReason {
            var sections = ["OutputLimitExceeded:"]
            if !stdout.isEmpty { sections.append(stdout) }
            if !stderr.isEmpty { sections.append(stderr) }
            sections.append(limitReason)
            return bounded(sections.joined(separator: "\n"))
        }
        if timedOut {
            return diagnostic(
                "Execution Timeout: exceeded \(String(format: "%g", timeout)) seconds", stdout, stderr)
        }
        let status = process.terminationStatus
        if process.terminationReason == .uncaughtSignal {
            return diagnostic("Process terminated by signal \(status)", stdout, stderr)
        }
        if status == 0 {
            return bounded(stdout)
        }
        if stderr.hasPrefix("MemoryLimitExceeded:") || stderr.hasPrefix("MemoryLimitConfigurationError:") {
            return diagnostic(stderr, stdout, "")
        }
        return diagnostic("Python exited with code \(status)", stdout, stderr)
    }

    private func diagnostic(_ header: String, _ stdout: String, _ stderr: String) -> String {
        var sections = [header]
        if !stdout.isEmpty { sections.append("Partial stdout:\n\(stdout)") }
        if !stderr.isEmpty { sections.append("Partial stderr:\n\(stderr)") }
        return bounded(sections.joined(separator: "\n\n"))
    }

    private func bounded(_ text: String) -> String {
        String(String.UnicodeScalarView(text.unicodeScalars.prefix(maxOutputChars)))
    }
}

// MARK: - Search

/// The `search` tool, a placeholder with no search backend: every query returns the reference
/// implementation's exhausted-retries observation, `Search failed after 3 attempts for query:
/// <query>` (the trimmed query; `Empty search query.` for an empty one), which is what the reference
/// agent sees when its search service is unreachable.
///
/// Replace it with a tool backed by a real search service to give the model search results; the
/// reference's format is numbered `Page i: <snippet>` lines, 10 results of up to 500 characters.
package struct SearchTool: Tool {
    package let name = "search"
    package let description = "Searches the web and returns the top results."

    @Generable
    package struct Arguments {
        @Guide(description: "The search query.")
        package var query: String

        package init(query: String) {
            self.query = query
        }
    }

    package init() {}

    package func call(arguments: Arguments) async throws -> String {
        let query = arguments.query.trimmingCharacters(in: .whitespacesAndNewlines)
        return query.isEmpty ? "Empty search query." : "Search failed after 3 attempts for query: \(query)"
    }
}
