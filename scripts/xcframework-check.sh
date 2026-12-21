#!/bin/bash
# Links a small Swift program against each slice of the XCFramework scripts/xcframework.sh made,
# as an app would. With a booted simulator's id as well, runs it there.
#
#   scripts/xcframework-check.sh out [simulator id]
set -euo pipefail

out="$(cd "${1:?the folder scripts/xcframework.sh made}" && pwd)"
simulator="${2:-}"
main="$(cd "$(dirname "$0")/.." && pwd)/crates/helicon-device-ffi/smoke/main.swift"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

link() { # <slice> <sdk> <target>
  local slice="$out/HeliconDevice.xcframework/$1"
  xcrun --sdk "$2" swiftc -target "$3" -F "$slice" -framework HeliconDevice \
    -Xlinker -rpath -Xlinker "$slice" "$main" -o "$work/$1"
  echo "$1 links"
}
link ios-arm64 iphoneos arm64-apple-ios26.0
link ios-arm64-simulator iphonesimulator arm64-apple-ios26.0-simulator
if [ -n "$simulator" ]; then
  xcrun simctl spawn "$simulator" "$work/ios-arm64-simulator"
fi
