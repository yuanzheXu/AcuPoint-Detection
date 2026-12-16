$procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -like '*train_ear*' -or $_.CommandLine -like '*train_face*' }
$procs | ForEach-Object {
    Write-Output ("stop {0} {1}" -f $_.ProcessId, $_.CommandLine)
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}
