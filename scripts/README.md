# Building the MIRA-DB database

`populate_db.py` loads the extraction outputs written by
`generate_template_models.py` into the database. It reads them from a folder
with one subfolder per paper. That folder can be on your machine or an S3
bucket mounted as a folder.

## What it reads

```
<root>/
  <pmid>/
   tm/
      <method> /
         <pmid>.json                 # template model
         <pmid>_intermediates.json   # ODEs, grounded concepts, annotations
         <pmid>_scenarios.json       # scenarios and parameters
   PMC<id>/
      PMC<id>/<name>.nxml            # article XML: title, authors, year
   <method>
      <pmid>.<ext>                   # file created by extraction method
                                     # usually .md or json .file
```

`<root>` defaults to `~/.data/mira/paper_extraction`. `<method>` is an
extraction method from `miradb/db/extraction_methods.json`, such as `marker`,
`mineru_text`, `mineru_image`, `xml_extraction` or `glm_ocr`.

## Database connection

The database is set in `~/.config/mira/db_config.ini` under a `[primary]`
section. A sample config file can be found at `miradb/db/default_db_config.ini`

## Running `populate_db.py`

Run it from the repository root, with `miradb` installed (`pip install -e .`):

```bash
python scripts/populate_db.py
```

| Option | Description |
|---|---|
| `--path DIR` | Root folder with one subfolder per paper (default: `~/.data/mira/paper_extraction`) |
| `--folder-alias FOLDER=METHOD` | Also load `tm/FOLDER` as extraction method `METHOD`, e.g. `xml_text=xml_extraction`. Can be repeated. |
| `--refresh` | Re-read scenario and `.nxml` files for papers already loaded, filling in anything missing |

The script creates any missing tables, then loads each extraction method's
template models and scenarios, then fills in each paper's title, authors and
year.

It's safe to re-run. Papers already in the database are skipped without
opening their files, so a re-run only reads papers that are new. Template
models already loaded are never replaced. To load a re-extracted model, delete
its rows first.

Annotations are loaded only for new papers. Use `populate_annotations.py` to
update annotations for papers already loaded.

To see which `tm/<method>` folder names exist and which ones
`populate_db.py` doesn't recognize, and so may need a `--folder-alias`, run:

```bash
python scripts/list_extraction_folders.py --path <root>
```

## Copying the data to S3

The database build needs only the JSON files under `tm/` and the `.nxml`
file in each `PMC…/` folder. These are a small part of the full folder. The
commands below keep the same `<pmid>/…` layout in the bucket.

### Using `aws s3 sync`

Start with a dry run, which lists what would be uploaded:

```bash
aws s3 sync ~/.data/mira/paper_extraction s3://<bucket>/mira/paper_extraction --exclude "*" --include "*/tm/*/*.json" --include "*/P*/*.nxml" --dryrun
```

Then run the same command without `--dryrun`:

```bash
aws s3 sync ~/.data/mira/paper_extraction s3://<bucket>/mira/paper_extraction --exclude "*" --include "*/tm/*/*.json" --include "*/P*/*.nxml"
```

`sync` uploads only new or changed files, so re-run it after each extraction
run.

## Loading the database from S3

`populate_db.py` reads ordinary files, so the bucket has to appear as a
folder. On an EC2 instance, give the instance an IAM role with
`s3:ListBucket` on the bucket and `s3:GetObject` on
`<bucket>/mira/paper_extraction/*`.

### On EC2: mount the bucket (no copy)

Install [Mountpoint for Amazon S3](https://github.com/awslabs/mountpoint-s3).
On Amazon Linux (use `arm64` in place of `x86_64` on Graviton):

```bash
wget https://s3.amazonaws.com/mountpoint-s3-release/latest/x86_64/mount-s3.deb
sudo apt-get install -y ./mount-s3.deb
```

Create the mount folder:

```bash
sudo mkdir -p /mnt/mira && sudo chown $USER /mnt/mira
```

Mount the bucket:

```bash
mount-s3 <bucket> /mnt/mira --prefix mira/ --read-only --metadata-ttl 300
```

Load the database:

```bash
python scripts/populate_db.py --path /mnt/mira/ --folder-alias xml_text=xml_extraction
```

`--metadata-ttl 300` caches folder listings for 5 minutes, which speeds up the
folder walk.

### Anywhere: download a copy

Mountpoint runs only on Linux. On macOS, or to keep a local copy, download
the files:

```bash
aws s3 sync s3://<bucket>/mira/paper_extraction ~/mira_s3/paper_extraction
```

Then load from the copy:

```bash
python scripts/populate_db.py --path ~/mira_s3/paper_extraction --folder-alias xml_text=xml_extraction
```

### Adding new papers later

1. Upload the new outputs with the same `aws s3 sync` command.
2. Re-run `populate_db.py` with the same arguments. Only the new papers' files
   are read.
