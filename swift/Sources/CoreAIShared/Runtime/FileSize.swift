// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation

extension URL {
    /// The on-disk byte size of the file or directory at this URL, summed over every file under it.
    /// Symlinks are followed, and each file is counted once. Nil if the path can't be read.
    public func recursiveFileSizeInBytes() -> Int? {
        var counted = Set<String>()
        return resolvingSymlinksInPath().fileSizeInBytes(counted: &counted)
    }

    /// The size of this (symlink-resolved) path; `counted` holds the real paths already summed.
    private func fileSizeInBytes(counted: inout Set<String>) -> Int? {
        let keys: Set<URLResourceKey> = [.isRegularFileKey, .isDirectoryKey, .isSymbolicLinkKey, .fileSizeKey]
        guard let values = try? resourceValues(forKeys: keys) else { return nil }
        guard counted.insert(standardizedFileURL.path).inserted else { return 0 }
        if values.isRegularFile == true {
            return values.fileSize
        }
        guard
            values.isDirectory == true,
            let files = FileManager.default.enumerator(
                at: self, includingPropertiesForKeys: Array(keys), options: [], errorHandler: nil)
        else { return nil }
        var total = 0
        for case let file as URL in files {
            guard let values = try? file.resourceValues(forKeys: keys) else { continue }
            if values.isSymbolicLink == true {
                // A symlink: size its target.
                total += file.resolvingSymlinksInPath().fileSizeInBytes(counted: &counted) ?? 0
            } else if values.isRegularFile == true, counted.insert(file.standardizedFileURL.path).inserted {
                total += values.fileSize ?? 0
            }
        }
        return total
    }
}
