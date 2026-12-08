"""Wait for this attempt's Pages artifact to appear before deployment."""
import json,os,time,urllib.request
url=f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}/artifacts"
for attempt in range(10):
    request=urllib.request.Request(url,headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],'Accept':'application/vnd.github+json','Cache-Control':'no-cache'})
    with urllib.request.urlopen(request,timeout=20) as response: artifacts=json.load(response)['artifacts']
    matches=[a for a in artifacts if a['name']==os.environ['ARTIFACT_NAME'] and not a['expired']]
    if len(matches)==1:
        print('Current attempt artifact is available');break
    if len(matches)>1:raise RuntimeError('Ambiguous attempt artifact')
    time.sleep(3)
else:raise RuntimeError('Uploaded artifact metadata did not become available')
