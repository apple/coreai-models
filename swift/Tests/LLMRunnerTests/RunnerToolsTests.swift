// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILanguageModels
import Foundation
import FoundationModels
import Testing

@testable import llm_runner

private let toolPython = ProcessInfo.processInfo.environment["LLM_RUNNER_PYTHON"] ?? "/usr/bin/python3"

@Suite("Python interpreter tool", .enabled(if: FileManager.default.isExecutableFile(atPath: toolPython)))
struct PythonInterpreterToolTests {
    let tool = PythonInterpreterTool(pythonPath: toolPython, timeout: 20)

    func run(_ code: String, _ tool: PythonInterpreterTool? = nil) async throws -> String {
        try await (tool ?? self.tool).call(arguments: .init(code: code))
    }

    @Test("prints stdout and a trailing bare expression")
    func output() async throws {
        #expect(try await run("x = 3\nprint(x)\nx * 2") == "3\n6")
    }

    @Test("reports a nonzero exit with the partial stderr")
    func error() async throws {
        let out = try await run("print('hi')\nraise ValueError('boom')")
        #expect(out.hasPrefix("Python exited with code 1\n\nPartial stdout:\nhi\n\nPartial stderr:\nTraceback"))
        #expect(out.hasSuffix("ValueError: boom"))
    }

    @Test("caps the output at 2000 characters")
    func outputLimit() async throws {
        let out = try await run("print('x' * 5000)")
        #expect(out.hasPrefix("OutputLimitExceeded:\n"))
        #expect(out.count == 2000)
    }

    @Test("counts characters, not bytes, across chunks: 2-byte characters fill the 2000-character cap")
    func multiByteLimit() async throws {
        // Escaped: a literal é in the argument may reach Python decomposed (e + U+0301).
        let out = try await run("print('\\u00e9' * 5000)")
        #expect(out.hasPrefix("OutputLimitExceeded:\n"))
        #expect(out.unicodeScalars.count == 2000)
        #expect(out.unicodeScalars.dropFirst("OutputLimitExceeded:\n".unicodeScalars.count).allSatisfy { $0 == "é" })
    }

    @Test("stops a process at the raw byte cap even when the characters fit")
    func rawByteLimit() async throws {
        // 2001 four-byte scalars are 8004 bytes: the first 8000 bytes decode to exactly 2000
        // characters, so only the raw cap (max(4096, 4 * 2000) bytes) ends the call, well before
        // the sleep or the 20 s timeout.
        let start = ContinuousClock.now
        let out = try await run(
            "import sys, time\nsys.stdout.write('\\U0001F600' * 2001)\nsys.stdout.flush()\ntime.sleep(30)")
        #expect(ContinuousClock.now - start < .seconds(10))
        #expect(out.hasPrefix("OutputLimitExceeded:\n\u{1F600}"))
        #expect(out.unicodeScalars.count == 2000)
        #expect(!out.contains("Timeout"))
    }

    @Test("returns soon after Python exits while a child still holds the pipes")
    func orphanedChild() async throws {
        let start = ContinuousClock.now
        let out = try await run("import subprocess\nsubprocess.Popen(['sleep', '5'])\nprint('done')")
        #expect(out == "done")
        #expect(ContinuousClock.now - start < .seconds(4))
    }

    @Test("times out")
    func timeout() async throws {
        let quick = PythonInterpreterTool(pythonPath: toolPython, timeout: 1)
        #expect(try await run("import time\ntime.sleep(5)", quick) == "Execution Timeout: exceeded 1 seconds")
    }

    @Test("does not see the caller's environment")
    func environment() async throws {
        setenv("LLM_RUNNER_TEST_SECRET", "hunter2", 1)
        defer { unsetenv("LLM_RUNNER_TEST_SECRET") }
        let out = try await run(
            "import os\nprint(os.environ.get('LLM_RUNNER_TEST_SECRET'))\nprint(','.join(sorted(os.environ)))")
        let lines = out.split(separator: "\n")
        #expect(lines.first == "None")
        let names = Set(lines.last?.split(separator: ",").map(String.init) ?? [])
        let allowed: Set = ["PATH", "LANG", "LC_ALL", "HOME", "TMPDIR", "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE"]
        #expect(allowed.isSubset(of: names))
        // Added by the interpreter, not inherited: macOS's `__CF_USER_TEXT_ENCODING`, the
        // developer-tools shim `/usr/bin/python3`'s SDK variables, and `LC_CTYPE=C.UTF-8` from
        // Python's C-locale coercion (PEP 538) when the caller's locale resolves to C.
        let added: Set = [
            "__CF_USER_TEXT_ENCODING", "SDKROOT", "CPATH", "LIBRARY_PATH", "MANPATH", "_", "LC_CTYPE",
        ]
        let inherited = names.intersection(ProcessInfo.processInfo.environment.keys)
        #expect(inherited.subtracting(allowed).subtracting(added).isEmpty)
    }

    @Test("runs in a fresh temporary directory that is deleted after the call")
    func workingDirectory() async throws {
        let code = """
            import os
            cwd = os.getcwd()
            print(cwd)
            print(cwd == os.path.realpath(os.environ['HOME']) == os.path.realpath(os.environ['TMPDIR']))
            print(os.listdir(cwd))
            _ = open('scratch.txt', 'w').write('x')
            """
        let first = try await run(code).split(separator: "\n").map(String.init)
        #expect(first.count == 3)
        #expect(first[1] == "True")
        #expect(first[2] == "[]")
        let directory = URL(fileURLWithPath: first[0])
        #expect(!FileManager.default.fileExists(atPath: directory.path))
        let temporary = try #require(realpath(FileManager.default.temporaryDirectory.path, nil))
        defer { free(temporary) }
        #expect(directory.deletingLastPathComponent().path == String(cString: temporary))
        #expect(UUID(uuidString: directory.lastPathComponent) != nil)

        let second = try await run(code).split(separator: "\n").map(String.init)
        #expect(second.first != first[0])
    }

    @Test("Seatbelt confines reads and writes to the call's own directory")
    func confinedFiles() async throws {
        let temporary = FileManager.default.temporaryDirectory
        let secret = temporary.appendingPathComponent("sandbox-secret-\(UUID().uuidString).txt")
        try "hunter2".write(to: secret, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: secret) }
        let escape = temporary.appendingPathComponent("sandbox-escape-\(UUID().uuidString).txt")
        defer { try? FileManager.default.removeItem(at: escape) }
        let code = """
            import os
            def attempt(action):
                try:
                    action()
                    return "allowed"
                except PermissionError:
                    return "denied"
            print(attempt(lambda: open('\(secret.path)').read()))
            print(attempt(lambda: open('\(escape.path)', 'w').write('x')))
            print(attempt(lambda: os.listdir('\(NSHomeDirectory())')))
            print(attempt(lambda: open('own.txt', 'w').write('x')))
            """
        #expect(try await run(code) == "denied\ndenied\ndenied\nallowed")
        #expect(!FileManager.default.fileExists(atPath: escape.path))
    }

    @Test("Seatbelt denies the network: a connection fails with EPERM, not ECONNREFUSED")
    func noNetwork() async throws {
        let code = """
            import socket
            try:
                socket.create_connection(("127.0.0.1", 9), timeout=2)
                print("connected")
            except OSError as error:
                print(error.errno)
            """
        #expect(try await run(code) == String(EPERM))
    }

    @Test("the profile quotes paths, so a quote or backslash in a path cannot end its string")
    func profileQuoting() {
        let layout = PythonInterpreterTool.InterpreterLayout(executable: "/py/bin/python", paths: [#"/py/a"b"#])
        let profile = PythonInterpreterTool.sandboxProfile(directory: #"/tmp/x\"y"#, interpreter: layout)
        #expect(profile.contains(#"(allow file-read* file-write* (subpath "/tmp/x\\\"y"))"#))
        #expect(profile.contains(#"(subpath "/py/a\"b")"#))
        #expect(profile.hasPrefix("(version 1)\n(deny default)\n"))
    }
}

@Suite("Runner tools")
struct RunnerToolsTests {
    @Test("the search placeholder returns the reference's no-backend observation")
    func searchPlaceholder() async throws {
        let search = SearchTool()
        #expect(search.name == "search")
        #expect(
            try await search.call(arguments: .init(query: " capital of France "))
                == "Search failed after 3 attempts for query: capital of France")
        #expect(try await search.call(arguments: .init(query: "  ")) == "Empty search query.")
    }

    @Test("search is always registered; python only with --tools python")
    func registration() throws {
        #expect(RunnerTool.tools(enabled: []).map(\.name) == ["search"])
        #expect(RunnerTool.tools(enabled: [.python]).map(\.name) == ["search", "python"])
        #expect(try RunnerTool.parseList("python") == [.python])
        #expect(try RunnerTool.parseList(" python, ") == [.python])
        #expect(throws: (any Error).self) { try RunnerTool.parseList("search") }
    }
}
