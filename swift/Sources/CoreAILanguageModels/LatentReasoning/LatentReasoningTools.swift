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
/// Each call is sandboxed twice over. The interpreter runs in a fresh temporary directory (its
/// working directory, `HOME`, and `TMPDIR`), deleted when the call returns, with an allow-listed
/// environment (``environment(home:parent:)``) instead of the caller's. And it runs under a
/// Seatbelt profile (``sandboxProfile(directory:interpreter:)``, applied with `sandbox-exec`): it
/// can read and write only that directory, read only the system's and the interpreter's own files,
/// run only system binaries and the interpreter's, and has no network. File metadata stays
/// visible (path resolution needs it), so code can tell whether a path exists but not read it or
/// list its directory. When the sandbox cannot be set up, the call fails; it never runs unconfined.
///
/// Failures (a timeout, an output limit, a nonzero exit, an interpreter that does not start) are
/// returned as the observation text the model is trained on, never thrown.
///
/// macOS only: it needs `Process` and `sandbox-exec`, which iOS does not have. On other platforms every
/// call returns an error observation and nothing is started.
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

    /// Seatbelt's command-line front end, which applies a profile to the process it starts.
    static let sandboxExec = "/usr/bin/sandbox-exec"

    /// What the sandbox lets an interpreter use: the binary to start (`sys.executable`, so a venv
    /// keeps its packages and an `xcrun` shim such as `/usr/bin/python3` is bypassed) and its
    /// directories (prefixes and `sys.path`), resolved through symlinks.
    package struct InterpreterLayout: Sendable, Equatable {
        package var executable: String
        package var paths: [String]

        package init(executable: String, paths: [String]) {
            self.executable = executable
            self.paths = paths
        }
    }

    private final class LayoutCache: @unchecked Sendable {
        let lock = NSLock()
        var layouts: [String: InterpreterLayout] = [:]
    }
    private static let layoutCache = LayoutCache()

    /// Asks the configured interpreter, outside the sandbox and with no model code, for its layout;
    /// cached per path (a failure is not).
    static func layout(of pythonPath: String) throws -> InterpreterLayout {
        #if os(macOS)
        layoutCache.lock.lock()
        let cached = layoutCache.layouts[pythonPath]
        layoutCache.lock.unlock()
        if let cached { return cached }

        let query = #"""
            import json, os, sys
            paths = {sys.prefix, sys.base_prefix, sys.exec_prefix, os.path.dirname(os.path.realpath(sys.executable))}
            paths.update(p for p in sys.path if p and os.path.isdir(p))
            print(json.dumps({"executable": sys.executable, "paths": sorted({os.path.realpath(p) for p in paths})}))
            """#
        let process = Process()
        process.executableURL = URL(fileURLWithPath: pythonPath)
        process.arguments = ["-c", query]
        process.currentDirectoryURL = URL(fileURLWithPath: "/")
        process.environment = environment(home: NSTemporaryDirectory(), parent: ProcessInfo.processInfo.environment)
        process.standardInput = FileHandle.nullDevice
        let output = Pipe()
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        let done = DispatchSemaphore(value: 0)
        process.terminationHandler = { _ in done.signal() }
        try process.run()
        let data = output.fileHandleForReading.readDataToEndOfFile()
        if done.wait(timeout: .now() + 30) == .timedOut {
            process.terminate()
            throw InferenceRuntimeError.invalidArgument("\(pythonPath) did not report its layout within 30 s")
        }
        struct Report: Decodable {
            let executable: String
            let paths: [String]
        }
        guard process.terminationStatus == 0, let report = try? JSONDecoder().decode(Report.self, from: data),
            !report.executable.isEmpty
        else {
            throw InferenceRuntimeError.invalidArgument("\(pythonPath) did not report its layout")
        }
        // Never open the whole file system or the home directory to the sandbox, whatever sys.path says.
        let home = realPath(NSHomeDirectory())
        let broad = Set(["/", "/Users", "/private", "/private/var", home])
        let layout = InterpreterLayout(
            executable: report.executable, paths: report.paths.filter { !broad.contains($0) })
        layoutCache.lock.lock()
        layoutCache.layouts[pythonPath] = layout
        layoutCache.lock.unlock()
        return layout
        #else
        throw InferenceRuntimeError.invalidArgument(
            "the python tool runs only on macOS: it needs Process and /usr/bin/sandbox-exec")
        #endif
    }

    /// `path` with every symlink resolved, as Seatbelt matches it (`/var/...` is `/private/var/...`).
    static func realPath(_ path: String) -> String {
        guard let resolved = realpath(path, nil) else { return path }
        defer { free(resolved) }
        return String(cString: resolved)
    }

    /// The Seatbelt profile of one call: deny by default; read and write `directory`; read the
    /// system's files and the interpreter's directories; run system binaries and the interpreter's;
    /// no network. `directory` and the layout's paths must be resolved (``realPath(_:)``).
    package static func sandboxProfile(directory: String, interpreter: InterpreterLayout) -> String {
        func string(_ s: String) -> String {
            "\"" + s.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"") + "\""
        }
        let own = interpreter.paths.map { "(subpath \(string($0)))" }.joined(separator: " ")
        return """
            (version 1)
            (deny default)
            (allow process-fork)
            (allow process-exec (subpath "/usr/bin") (subpath "/bin") (subpath "/usr/sbin") (subpath "/sbin") \
            (literal \(string(interpreter.executable))) \(own))
            (allow signal (target same-sandbox))
            (allow sysctl-read)
            (allow ipc-posix-sem)
            (allow file-read-metadata)
            (allow file-read-data (literal "/"))
            (allow file-read* (subpath "/usr") (subpath "/System") (subpath "/private/etc") \
            (subpath "/private/var/db/timezone") (literal "/dev/null") (literal "/dev/urandom") (literal "/dev/random") \
            \(own))
            (allow file-read* file-write* (subpath \(string(directory))))
            (allow file-write-data (literal "/dev/null"))
            """
    }

    // The bootstrap below is adapted from togethercomputer/HybridAgent
    // (hybrid_agent/tools/python_tool.py, commit 1b41ceb), under its MIT license:
    //
    // MIT License
    //
    // Copyright (c) 2026 The HybridAgent Authors
    //
    // Permission is hereby granted, free of charge, to any person obtaining a copy
    // of this software and associated documentation files (the "Software"), to deal
    // in the Software without restriction, including without limitation the rights
    // to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    // copies of the Software, and to permit persons to whom the Software is
    // furnished to do so, subject to the following conditions:
    //
    // The above copyright notice and this permission notice shall be included in all
    // copies or substantial portions of the Software.
    //
    // THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    // IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    // FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    // AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    // LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    // OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    // SOFTWARE.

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
        #if os(macOS)
        let maxOutputBytes = max(4_096, maxOutputChars * 4)
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        } catch {
            return String("Error: could not start Python process: \(error)".prefix(maxOutputChars))
        }
        defer { try? FileManager.default.removeItem(at: directory) }
        guard FileManager.default.isExecutableFile(atPath: Self.sandboxExec) else {
            return String(
                "Error: could not start Python process: \(Self.sandboxExec) is not available".prefix(maxOutputChars))
        }
        let layout: InterpreterLayout
        do {
            layout = try Self.layout(of: pythonPath)
        } catch {
            return String("Error: could not start Python process: \(error)".prefix(maxOutputChars))
        }
        let profile = Self.sandboxProfile(directory: Self.realPath(directory.path), interpreter: layout)
        let process = Process()
        process.executableURL = URL(fileURLWithPath: Self.sandboxExec)
        process.arguments = [
            "-p", profile, layout.executable, "-c", Self.bootstrap, String(Self.memoryLimitBytes), code,
        ]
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
        #else
        return String(
            "Error: could not start Python process: the python tool runs only on macOS".prefix(maxOutputChars))
        #endif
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
