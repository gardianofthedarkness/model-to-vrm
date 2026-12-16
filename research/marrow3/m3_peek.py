import subprocess; print(subprocess.run('tail -n 6 /content/m3job/job.log; free -g | sed -n 2p', shell=True, capture_output=True, text=True).stdout)
