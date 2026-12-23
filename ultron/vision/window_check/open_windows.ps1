param([string]$kind, [string]$list, [string]$places, [int]$seconds = 20)
# Opens every window of the list far off the screen: never activated, not on the taskbar, not on top. Ends by itself.
#   old      Windows Forms that ignores display scaling, labels drawn by GDI+ (older .NET programs)
#   old_gdi  the same, labels drawn by GDI (classic programs)
#   new      Windows Forms that knows about scaling, everything drawn by GDI
#   wpf      WPF (DirectWrite); the windows come as XAML
# Then writes where every piece of text stands, in the window's own pixels, from the window's top left corner.
$ErrorActionPreference = 'Stop'
$all = [IO.File]::ReadAllText($list) | ConvertFrom-Json
$found = New-Object Collections.ArrayList
$sign = @'
using System; using System.Runtime.InteropServices;
public static class Win {
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern uint GetDpiForWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
  [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
  [DllImport("dwmapi.dll")] public static extern int DwmSetWindowAttribute(IntPtr h, int what, ref int value, int size);
  public static void Dark(IntPtr h) { int one = 1; DwmSetWindowAttribute(h, 20, ref one, 4); }
  public static bool InFront() { uint pid; GetWindowThreadProcessId(GetForegroundWindow(), out pid); return pid == (uint)System.Diagnostics.Process.GetCurrentProcess().Id; }
}
'@
Add-Type -TypeDefinition $sign
function Note-Place($win, $type, $text, $x, $y, $w, $h) { [void]$found.Add(@{ win = $win; type = $type; text = [string]$text; x = [double]$x; y = [double]$y; w = [double]$w; h = [double]$h }) }

if ($kind -ne 'wpf') {
  if ($kind -eq 'new') { [void][Win]::SetProcessDPIAware() }
  Add-Type -AssemblyName System.Windows.Forms, System.Drawing
  if ($kind -ne 'old') { [Windows.Forms.Application]::SetCompatibleTextRenderingDefault($false) }
  if ($kind -eq 'new') { [Windows.Forms.Application]::EnableVisualStyles() }
  Add-Type -WarningAction SilentlyContinue -ReferencedAssemblies System.Windows.Forms, System.Drawing -TypeDefinition @'
using System.Drawing; using System.Windows.Forms;
public class QuietForm : Form {
  protected override bool ShowWithoutActivation { get { return true; } }
  protected override CreateParams CreateParams { get { CreateParams p = base.CreateParams; p.ExStyle |= 0x08000000; return p; } }
}
public class Plain : ToolStripSystemRenderer {
  protected override void OnRenderToolStripBackground(ToolStripRenderEventArgs e) { using (var b = new SolidBrush(e.ToolStrip.BackColor)) e.Graphics.FillRectangle(b, e.AffectedBounds); }
  protected override void OnRenderToolStripBorder(ToolStripRenderEventArgs e) { }
}
'@
  $s = $(if ($kind -eq 'new') { 1.5 } else { 1.0 })
  function Px($n) { [int][Math]::Round([double]$n * $s) }
  function Col($c) { [Drawing.ColorTranslator]::FromHtml($c) }
  $forms = @()
  foreach ($one in $all) {
    $c = $one.colours
    $f = New-Object QuietForm
    $f.AutoScaleMode = 'None'; $f.Text = $one.title; $f.StartPosition = 'Manual'; $f.ShowInTaskbar = $false; $f.Left = -4000; $f.Top = 60
    $f.ClientSize = New-Object Drawing.Size((Px $one.w), (Px $one.h))
    $f.BackColor = Col $c.panel; $f.ForeColor = Col $c.ink
    $f.Font = New-Object Drawing.Font($one.font[0], [single]$one.font[1])
    if ($f.Font.Name -ne $one.font[0]) { throw "no font $($one.font[0])" }
    if ($one.layout -eq 'text' -or $one.layout -eq 'table') { $f.BackColor = Col $c.back }
    $made = @()
    foreach ($it in $one.items) {
      switch ($it.t) {
        'menu' {
          $m = New-Object Windows.Forms.MenuStrip; $m.Font = $f.Font; $m.Renderer = New-Object Plain; $m.BackColor = Col $c.panel; $m.ForeColor = Col $c.ink
          foreach ($t in $it.words) { $i = New-Object Windows.Forms.ToolStripMenuItem($t); $i.ForeColor = Col $c.ink; [void]$m.Items.Add($i) }
          $f.Controls.Add($m); $made += , @('menu', $m, $it) }
        'label' {
          $l = New-Object Windows.Forms.Label; $l.AutoSize = $true; $l.Location = New-Object Drawing.Point((Px $it.x), (Px $it.y)); $l.Text = $it.text; $l.UseMnemonic = $false
          if ($it.size) { $l.Font = New-Object Drawing.Font($one.font[0], [single]$it.size, [Drawing.FontStyle]$(if ($it.bold) { 'Bold' } else { 'Regular' })) }
          if ($it.grey) { $l.ForeColor = Col $c.grey }
          $f.Controls.Add($l); $made += , @('label', $l, $it) }
        'para' {
          $l = New-Object Windows.Forms.Label; $l.AutoSize = $true; $l.Location = New-Object Drawing.Point((Px $it.x), (Px $it.y)); $l.UseMnemonic = $false; $l.Text = $it.lines -join "`r`n"
          $f.Controls.Add($l); $made += , @('para', $l, $it) }
        'list' {
          $l = New-Object Windows.Forms.ListBox; $l.IntegralHeight = $false; $l.BorderStyle = 'FixedSingle'; $l.BackColor = Col $c.field; $l.ForeColor = Col $c.ink
          $l.Items.AddRange([object[]]$it.lines); $l.SelectedIndex = $it.on
          $f.Controls.Add($l); $l.Bounds = New-Object Drawing.Rectangle((Px $it.x), (Px $it.y), (Px $it.w), ($l.ItemHeight * $it.lines.Count + 6)); $made += , @('list', $l, $it) }
        'edit' {
          $b = New-Object Windows.Forms.TextBox; $b.BorderStyle = 'FixedSingle'; $b.BackColor = Col $c.field; $b.ForeColor = Col $c.ink; $b.WordWrap = $false; $b.TabStop = $false
          $b.Multiline = $it.lines.Count -gt 1; $f.Controls.Add($b); $b.Location = New-Object Drawing.Point((Px $it.x), (Px $it.y)); $b.Width = Px $it.w
          if ($b.Multiline) { $b.Height = $b.Font.Height * $it.lines.Count + 10 }
          $b.Text = $it.lines -join "`r`n"; $made += , @('edit', $b, $it) }
        'check' {
          $k = New-Object Windows.Forms.CheckBox; $k.AutoSize = $true; $k.Location = New-Object Drawing.Point((Px $it.x), (Px $it.y)); $k.Text = $it.text; $k.Checked = $it.on; $k.UseMnemonic = $false
          $f.Controls.Add($k); $made += , @('check', $k, $it) }
        'button' {
          $b = New-Object Windows.Forms.Button; $b.Bounds = New-Object Drawing.Rectangle((Px $it.x), (Px $it.y), (Px $it.w), (Px $it.h)); $b.Text = $it.text
          if ($one.dark) { $b.FlatStyle = 'Flat'; $b.BackColor = Col $c.field; $b.ForeColor = Col $c.ink }
          $f.Controls.Add($b); $made += , @('button', $b, $it) }
      }
    }
    if ($one.dark) { [Win]::Dark($f.Handle) }
    $f.Show()
    foreach ($p in $made) { if ($p[0] -eq 'edit' -and $p[1].Multiline) {        # as tall as its lines really are
        $b = $p[1]; $n = $p[2].lines.Count; $a = $b.GetPositionFromCharIndex(0).Y; $z = $b.GetPositionFromCharIndex($b.GetFirstCharIndexFromLine($n - 1)).Y; $b.Height = [int](($z - $a) * $n / ($n - 1)) + 2 * $a + 6 } }
    foreach ($p in $made) { if ($p[0] -eq 'list') { $p[1].TopIndex = 0; $p[1].Height = $p[1].GetItemRectangle(0).Height * $p[1].Items.Count + 6 } }
    $forms += , @($f, $made)
  }
  for ($k = 0; $k -lt 10; $k++) { [Windows.Forms.Application]::DoEvents(); Start-Sleep -Milliseconds 30 }
  $n = 0
  foreach ($pair in $forms) {
    $f = $pair[0]; $r = New-Object Win+RECT; [void][Win]::GetWindowRect($f.Handle, [ref]$r)
    foreach ($p in $pair[1]) {
      $type, $ctl, $it = $p[0], $p[1], $p[2]
      $o = $ctl.PointToScreen((New-Object Drawing.Point(0, 0))); $x = $o.X - $r.L; $y = $o.Y - $r.T
      switch ($type) {
        'menu' { foreach ($i in $ctl.Items) { Note-Place $n $type $i.Text ($x + $i.Bounds.X) ($y + $i.Bounds.Y) $i.Bounds.Width $i.Bounds.Height } }
        'para' { $lh = $(if ($kind -eq 'old') { $ctl.Font.GetHeight(96) } else { $ctl.Height / $it.lines.Count }); for ($i = 0; $i -lt $it.lines.Count; $i++) { Note-Place $n $type $it.lines[$i] $x ($y + $i * $lh) ([Windows.Forms.TextRenderer]::MeasureText($it.lines[$i], $ctl.Font).Width) $lh } }
        'list' { for ($i = 0; $i -lt $ctl.Items.Count; $i++) { $q = $ctl.GetItemRectangle($i); Note-Place $n $type $ctl.Items[$i] ($x + $q.X) ($y + $q.Y) $q.Width $q.Height } }
        'edit' { for ($i = 0; $i -lt $it.lines.Count; $i++) { $q = $ctl.GetPositionFromCharIndex($ctl.GetFirstCharIndexFromLine($i)); Note-Place $n $type $it.lines[$i] ($x + $q.X) ($y + $q.Y) ([Windows.Forms.TextRenderer]::MeasureText($it.lines[$i], $ctl.Font).Width) $ctl.Font.Height } }
        default { Note-Place $n $type $ctl.Text $x $y $ctl.Width $ctl.Height }
      }
    }
    $n++
  }
  $dpi = @($forms | ForEach-Object { [Win]::GetDpiForWindow($_[0].Handle) })
  $pump = { [Windows.Forms.Application]::DoEvents() }
}
else {
  Add-Type -AssemblyName PresentationFramework, PresentationCore, WindowsBase
  $wins = @(foreach ($one in $all) { $w = [Windows.Markup.XamlReader]::Parse($one.xaml)
    if ($one.dark) { [Win]::Dark((New-Object Windows.Interop.WindowInteropHelper($w)).EnsureHandle()) }
    $w.Show(); $w })
  $pump = { [Windows.Threading.Dispatcher]::CurrentDispatcher.Invoke([Action] {}, 'Background') }
  for ($k = 0; $k -lt 10; $k++) { & $pump; Start-Sleep -Milliseconds 30 }
  function Walk($e, $n, $r, $s) {
    $kids = [Windows.Media.VisualTreeHelper]::GetChildrenCount($e)
    if ($e -is [Windows.Controls.TextBlock] -and $e.IsVisible) {
      $o = $e.PointToScreen((New-Object Windows.Point(0, 0)))
      $text = (New-Object Windows.Documents.TextRange($e.ContentStart, $e.ContentEnd)).Text
      $lines = @($text -split "`r?`n"); $lh = $e.ActualHeight * $s / $lines.Count
      for ($i = 0; $i -lt $lines.Count; $i++) { if ($lines[$i].Trim()) { Note-Place $n 'label' $lines[$i] ($o.X - $r.L) ($o.Y - $r.T + $i * $lh) ($e.ActualWidth * $s) $lh } }
      return
    }
    if ($e -is [Windows.Controls.TextBox]) {
      for ($i = 0; $i -lt $e.LineCount; $i++) {
        $c = $e.GetCharacterIndexFromLineIndex($i); $t = $e.GetLineText($i).TrimEnd("`r", "`n"); $a = $e.GetRectFromCharacterIndex($c); $b = $e.GetRectFromCharacterIndex($c + $t.Length)
        $o = $e.PointToScreen($a.TopLeft); if ($t.Trim()) { Note-Place $n 'edit' $t ($o.X - $r.L) ($o.Y - $r.T) (($b.Left - $a.Left) * $s) ($a.Height * $s) } }
      return
    }
    for ($i = 0; $i -lt $kids; $i++) { Walk ([Windows.Media.VisualTreeHelper]::GetChild($e, $i)) $n $r $s }
  }
  $n = 0; $dpi = @()
  foreach ($w in $wins) {
    $h = (New-Object Windows.Interop.WindowInteropHelper($w)).Handle; $r = New-Object Win+RECT; [void][Win]::GetWindowRect($h, [ref]$r); $d = [Win]::GetDpiForWindow($h); $dpi += $d
    Walk $w $n $r ($d / 96.0); $n++
  }
}
$front = [Win]::InFront()
[IO.File]::WriteAllText($places, (ConvertTo-Json -Compress -Depth 4 @{ dpi = $dpi; places = $found; took_focus = $front }))
$end = [DateTime]::Now.AddSeconds($seconds)
while ([DateTime]::Now -lt $end) { & $pump; Start-Sleep -Milliseconds 40 }
