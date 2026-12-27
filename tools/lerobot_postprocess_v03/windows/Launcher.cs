using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("LeRobot 数据工作台 v0.3.2")]
[assembly: AssemblyProduct("LeRobot Postprocess")]
[assembly: AssemblyVersion("0.3.2.0")]
[assembly: AssemblyFileVersion("0.3.2.0")]

internal static class Launcher
{
    [STAThread]
    private static int Main(string[] args)
    {
        string directory = AppDomain.CurrentDomain.BaseDirectory;
        string python = Path.Combine(directory, "runtime", "python.exe");
        var command = new StringBuilder("-B -X utf8 -m tools.lerobot_postprocess_v03.desktop");
        foreach (string arg in args)
        {
            command.Append(' ').Append(Quote(arg));
        }

        try
        {
            var start = new ProcessStartInfo(python, command.ToString())
            {
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardError = true,
                RedirectStandardOutput = true,
                StandardErrorEncoding = Encoding.UTF8,
                WorkingDirectory = directory
            };
            using (Process editor = Process.Start(start))
            {
                var errorTail = new StringBuilder();
                editor.ErrorDataReceived += delegate(object sender, DataReceivedEventArgs item)
                {
                    if (item.Data == null)
                    {
                        return;
                    }
                    errorTail.AppendLine(item.Data);
                    if (errorTail.Length > 8000)
                    {
                        errorTail.Remove(0, errorTail.Length - 8000);
                    }
                };
                editor.OutputDataReceived += delegate { };
                editor.BeginErrorReadLine();
                editor.BeginOutputReadLine();
                editor.WaitForExit();
                if (editor.ExitCode == 0)
                {
                    return 0;
                }
                string details = errorTail.ToString().Trim();
                string log = SaveError(details);
                string message = "桌面程序退出，退出码 " + editor.ExitCode + "。";
                if (log != null)
                {
                    message += "\n\n启动日志：" + log;
                }
                else if (details.Length > 0)
                {
                    message += "\n\n" + details;
                }
                ShowError(message);
                return editor.ExitCode;
            }
        }
        catch (Exception error)
        {
            ShowError("无法启动。请确认已完整解压应用目录。\n\n" + error.Message);
            return 1;
        }
    }

    private static string Quote(string value)
    {
        var argument = new StringBuilder("\"");
        int slashes = 0;
        foreach (char character in value)
        {
            if (character == '\\')
            {
                slashes++;
                continue;
            }
            argument.Append('\\', character == '"' ? 2 * slashes + 1 : slashes);
            argument.Append(character);
            slashes = 0;
        }
        return argument.Append('\\', 2 * slashes).Append('"').ToString();
    }

    private static void ShowError(string message)
    {
        MessageBox.Show(message, "LeRobot 数据工作台", MessageBoxButtons.OK, MessageBoxIcon.Error);
    }

    private static string SaveError(string details)
    {
        if (details.Length == 0)
        {
            return null;
        }
        try
        {
            string appdata = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            string folder = Path.Combine(appdata, "LeRobot", "LeRobotPostprocess-v0.3");
            Directory.CreateDirectory(folder);
            string log = Path.Combine(folder, "launcher-error.log");
            File.WriteAllText(log, details, Encoding.UTF8);
            return log;
        }
        catch (IOException) { return null; }
        catch (UnauthorizedAccessException) { return null; }
    }
}
