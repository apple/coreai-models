// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

// MARK: - Session Cursor

/// The engine-independent part of a session: the processed-token cursor, the token history behind
/// implicit prefix caching, the in-flight generation, and the last prefix-hit count.
///
/// A reference type, owned by one session object; never copy it into another session.
package final class SessionCursor {
    /// Tokens processed so far (incremental-inference cursor).
    var processedTokenCount: Int = 0

    /// Token history backing implicit prefix caching.
    var history = TokenHistory()

    /// This session's in-flight generation. A new generation cancels only this session's previous one.
    let tokenBox = GenerationTokenBox()

    /// Prefix-cache hit count of this session's last generation.
    var lastPrefixHitCount: Int = 0
}
