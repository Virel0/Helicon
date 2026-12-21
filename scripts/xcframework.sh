#!/bin/bash
# Builds helicon-device-ffi for iPhone and its simulator, as the zipped XCFramework a Swift
# package takes: HeliconDevice.xcframework.zip in the folder given, which mustn't exist yet.
# Prints the zip's SHA-256, which is the checksum Swift Package Manager wants.
#
# Each slice is a dynamic framework: a few megabytes, holding only the code used, where the
# static library is 80 MB of everything it might need. The app signs it when it embeds it.
#
# The same commit gives the same bytes from any folder of one machine: build paths are taken out,
# and the archive holds no dates and lists its files in one order. Its Info.plist is written
# here because `xcodebuild -create-xcframework` lists the libraries in any order.
#
#   scripts/xcframework.sh out
set -euo pipefail

out="${1:?the folder to make, e.g. out}"
root="$(cd "$(dirname "$0")/.." && pwd)"
mkdir "$out"
out="$(cd "$out" && pwd)"
export IPHONEOS_DEPLOYMENT_TARGET="26.0"
export ZERO_AR_DATE=1 CARGO_INCREMENTAL=0
cargo_home="${CARGO_HOME:-$HOME/.cargo}"
target_dir="${CARGO_TARGET_DIR:-$root/target}"
sysroot="$(cd "$root" && rustc --print sysroot)"
export RUSTFLAGS="--remap-path-prefix=$root=/helicon --remap-path-prefix=$cargo_home=/cargo --remap-path-prefix=$sysroot=/rust --remap-path-prefix=$target_dir=/target"

version="$(cd "$root" && cargo metadata --locked --no-deps --format-version 1 |
  plutil -extract packages.0.version raw -o - -)"
framework="$out/HeliconDevice.xcframework"
slice() { # <Rust target> <folder> <platform>
  (cd "$root" && cargo rustc --locked --release -p helicon-device-ffi --lib --crate-type cdylib \
    --target "$1" -- -C link-arg=-Wl,-install_name,@rpath/HeliconDevice.framework/HeliconDevice \
    -C link-arg=-Wl,-reproducible)
  local bundle="$framework/$2/HeliconDevice.framework"
  mkdir -p "$bundle/Headers" "$bundle/Modules"
  cp "$target_dir/$1/release/libhelicon_device_ffi.dylib" "$bundle/HeliconDevice"
  strip -S -x "$bundle/HeliconDevice"
  cp "$root/crates/helicon-device-ffi/include/helicon_device.h" "$bundle/Headers/"
  cat > "$bundle/Modules/module.modulemap" <<'MAP'
framework module HeliconDevice {
    umbrella header "helicon_device.h"
    export *
}
MAP
  cat > "$bundle/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleExecutable</key>
	<string>HeliconDevice</string>
	<key>CFBundleIdentifier</key>
	<string>io.github.virel0.helicon.device</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>CFBundleName</key>
	<string>HeliconDevice</string>
	<key>CFBundlePackageType</key>
	<string>FMWK</string>
	<key>CFBundleShortVersionString</key>
	<string>$version</string>
	<key>CFBundleSupportedPlatforms</key>
	<array>
		<string>$3</string>
	</array>
	<key>CFBundleVersion</key>
	<string>$version</string>
	<key>MinimumOSVersion</key>
	<string>$IPHONEOS_DEPLOYMENT_TARGET</string>
</dict>
</plist>
PLIST
  plutil -lint -s "$bundle/Info.plist"
  # Stripping broke the linker's own signature. This one names no one; the app puts its own over
  # it when it embeds the framework.
  codesign --force --sign - --timestamp=none "$bundle"
}
slice aarch64-apple-ios ios-arm64 iPhoneOS
slice aarch64-apple-ios-sim ios-arm64-simulator iPhoneSimulator

entry() { # <folder> [more keys]
  cat <<PLIST
		<dict>
			<key>BinaryPath</key>
			<string>HeliconDevice.framework/HeliconDevice</string>
			<key>LibraryIdentifier</key>
			<string>$1</string>
			<key>LibraryPath</key>
			<string>HeliconDevice.framework</string>
			<key>SupportedArchitectures</key>
			<array>
				<string>arm64</string>
			</array>
			<key>SupportedPlatform</key>
			<string>ios</string>${2:-}
		</dict>
PLIST
}
{
  cat <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>AvailableLibraries</key>
	<array>
PLIST
  entry ios-arm64
  entry ios-arm64-simulator $'\n\t\t\t<key>SupportedPlatformVariant</key>\n\t\t\t<string>simulator</string>'
  cat <<'PLIST'
	</array>
	<key>CFBundlePackageType</key>
	<string>XFWK</string>
	<key>XCFrameworkFormatVersion</key>
	<string>1.0</string>
</dict>
</plist>
PLIST
} > "$framework/Info.plist"
plutil -lint -s "$framework/Info.plist"
cp "$root/LICENSE" "$framework/LICENSE"

# Nothing of the machine it was built on may be left in it.
if grep -rqF -e "$HOME/" -e "$root/" "$framework"; then
  echo "a build path is left in the library" >&2
  exit 1
fi

cd "$out"
find HeliconDevice.xcframework -exec touch -h -t 202001010000 {} +
find HeliconDevice.xcframework -exec chmod u=rwX,go=rX {} +
find HeliconDevice.xcframework -type f | LC_ALL=C sort | TZ=UTC zip -q -X -9 HeliconDevice.xcframework.zip -@
shasum -a 256 HeliconDevice.xcframework.zip
