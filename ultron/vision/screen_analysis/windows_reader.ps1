# Read the text in a picture with the reader built into Windows (Windows.Media.Ocr, offline).
# Each line in (stdin) is a PNG as base64. For each, one line out (stdout): base64 of UTF-8 JSON,
# {"lines": [{"text","x","y","w","h"}, ...], "angle": degrees, "width", "height"} or {"error": "..."}. Ends when stdin closes. Nothing is written to disk.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime] | Out-Null
[Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType = WindowsRuntime] | Out-Null
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Wait-Op($op, [Type]$type) { $t = $asTask.MakeGenericMethod($type).Invoke($null, @($op)); $t.Wait(-1) | Out-Null; $t.Result }

function Read-Picture([string]$data) {
$bytes = [Convert]::FromBase64String($data)
$memory = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
$out = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForWrite($memory)
$out.Write($bytes, 0, $bytes.Length); $out.Flush()
$memory.Seek(0)
$decoder = Wait-Op ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($memory)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Wait-Op ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$read = Wait-Op ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
$lines = @(foreach ($line in $read.Lines) {
    $x = 1e9; $y = 1e9; $r = 0; $b = 0
    foreach ($word in $line.Words) {
        $box = $word.BoundingRect
        $x = [Math]::Min($x, $box.X); $y = [Math]::Min($y, $box.Y)
        $r = [Math]::Max($r, $box.X + $box.Width); $b = [Math]::Max($b, $box.Y + $box.Height)
    }
    @{ text = $line.Text; x = $x; y = $y; w = $r - $x; h = $b - $y }
})
$wide = $bitmap.PixelWidth; $high = $bitmap.PixelHeight
$bitmap.Dispose(); $out.Dispose(); $memory.Dispose()
return @{ lines = $lines; angle = $(if ($null -ne $read.TextAngle) { [double]$read.TextAngle } else { 0.0 }); width = $wide; height = $high }
}

$engine = $null
foreach ($l in [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages) {
    if ($l.LanguageTag -like 'en*') { $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($l); break }
}
$in = New-Object System.IO.StreamReader([Console]::OpenStandardInput(), [Text.Encoding]::ASCII, $false, 1048576)
while ($null -ne ($data = $in.ReadLine())) {
    try {
        if ($null -eq $engine) { throw 'no English text reader is installed' }
        $answer = Read-Picture $data
    } catch { $answer = @{ error = [string]$_.Exception.Message } }
    $json = ConvertTo-Json -InputObject $answer -Compress -Depth 4
    [Console]::Out.WriteLine([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($json)))
    [Console]::Out.Flush()
}
